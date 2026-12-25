"""Convert a NIfTI file into one pyramided ``ArrayDataset``, placed by its own affine.

The voxel grid is uploaded as stored, never reoriented: ``dim_info``/``slice_start`` index
it, and orientation (oblique included) lives on a BY_DIMENSION affine edge into the world.
"""

from __future__ import annotations

import base64
import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import nibabel as nib
import numpy as np
import xarray as xr
from arkitekt import App, DescriptorOperator, Requires, Task, run
from mikro import Mikro, build_pyramid, canonical, scales_from, space_3d
from mikro.api.schema import (
    ArrayDataset,
    AxisAnchorInput,
    AxisType,
    Blending,
    ColorMap,
    CoordinateAnchorInput,
    DimensionPartInput,
    File,
    LabelInput,
    PartKind,
    PlacementValidity,
    PreferredView,
    ProjectionMode,
    Scene,
    SourceFileInput,
    ValueHistogramInput,
    ValueMeaningInput,
    ValueRelation,
)
from mikro.arkitekt.specs import EXTENSION
from mikro.inputs.render import FALLBACK_COLORS, RGB_PRIMARIES, composite_graph, rgba
from mikro.pyramid import axes_for

from facts import facts_of
from logos import declare_logos, logo_of
from recorded import text
from scan_recording import meaning, recorded

logger = logging.getLogger(__name__)

# The version of the app. A release is the commit tagged with it (v1.2.3).
__version__ = "0.1.0"

app = App(
    "nifti-converter",
    __version__,
    description=(
        "Converts NIfTI volumes (.nii, .nii.gz) into pyramided mikro datasets, with the "
        "full header, placed into their anatomical space by the file's own affine."
    ),
    author="jhnnsrs",
)
app.register_client(Mikro)
declare_logos(app)


WORLD_AXES = ("z", "y", "x")

# nibabel's dim[1..7]; i/j/k are named x/y/z (fastest first), dim5 is NIfTI's "vector".
NIFTI_DIM_NAMES = ("x", "y", "z", "t", "c", "u", "v")

AXIS_TYPES: dict[str, AxisType] = {
    "t": AxisType.TIME,
    "c": AxisType.CHANNEL,
    "z": AxisType.SPACE,
    "y": AxisType.SPACE,
    "x": AxisType.SPACE,
}

AXIS_LONG_NAMES = {
    "t": "time",
    "c": "channel",
    "z": "depth",
    "y": "height",
    "x": "width",
    "u": "dim6",
    "v": "dim7",
}

# `ValueHistogramInput.from_array` forces what it is given; above this per channel the
# histogram comes from the coarsest pyramid level.
HISTOGRAM_BUDGET_BYTES = 256 * 1024 * 1024

# `unknown` is absent on purpose: `spatial_unit` assumes mm for it.
SPATIAL_UNITS = {"meter": "meter", "mm": "millimeter", "micron": "micrometer"}
SPATIAL_SYMBOLS = {"meter": "m", "millimeter": "mm", "micrometer": "um"}

# sform/qform code label -> the space the affine maps into.
XFORM_SPACES = {
    "scanner": "scanner anat",
    "aligned": "aligned anat",
    "talairach": "Talairach",
    "mni": "MNI152",
    "template": "template",
}

# Frames shared across files, so a second MNI152 file lands in the same space.
GLOBAL_XFORM_REFERENCES = {
    "talairach": "nifti:talairach",
    "mni": "nifti:mni152",
}

# Shared frames that are templates: each is an atlas, so an edge into it is NORMALIZING.
TEMPLATE_REFERENCES = {"nifti:talairach", "nifti:mni152"}

# Until the client is regenerated with `createAtlas`.
ENSURE_TEMPLATE = """
mutation EnsureTemplate($input: CreateAtlasInput!) {
  createAtlas(input: $input) { id }
}
"""


def ensure_template(mikro: Mikro, world: Any, reference: str) -> None:
    """The template's frame is an atlas (no structures): one per organization, by reference."""
    mikro.rath.query(
        ENSURE_TEMPLATE,
        {"input": {"name": world.name, "frame": world.id, "reference": reference}},
    )


# Intents drawn on a heat ramp rather than grayscale.
STATISTICAL_INTENTS = frozenset(
    {
        "correlation", "t test", "f test", "z score", "chi2", "beta", "binomial",
        "gamma", "poisson", "normal", "f test nonc", "chi2 nonc", "logistic",
        "laplace", "uniform", "t test nonc", "weibull", "chi", "invgauss", "extval",
        "p value", "log p value", "log10 p value", "estimate", "zscore",
    }
)  # fmt: skip

PROJECTIONS = {
    "mip": ProjectionMode.MIP,
    "attenuated_mip": ProjectionMode.ATTENUATED_MIP,
    "volume": ProjectionMode.VOLUME,
    "isosurface": ProjectionMode.ISOSURFACE,
}

REDUCTIONS = ("max", "mean", "sum", "min", "nearest")

# NIfTI names no modality, so the caller does; "none" keeps the header only.
MODALITIES = ("mr", "ct", "none")

# Reverses (i, j, k) <-> (z, y, x); every matrix crossing conventions is conjugated by it.
REVERSE = np.eye(3)[::-1]


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def number(value: Any) -> float | None:
    """A header field as a finite float, or None."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


# ---------------------------------------------------------------------------
# The header
# ---------------------------------------------------------------------------


def jsonable(value: Any) -> Any:
    """A header value for ``json.dumps``; non-finite floats become None (NaN is not JSON)."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return text(value)
        if value.ndim == 0:  # most header fields are 0-d arrays
            return jsonable(value.item())
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return text(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    return value


def axis_codes(affine: Any) -> tuple[str, ...]:
    """The anatomical direction of each voxel axis (i, j, k), e.g. ('R', 'A', 'S')."""
    try:
        return tuple(nib.aff2axcodes(np.asarray(affine, dtype=float)))
    except Exception:  # a singular affine has no orientation
        return ()


def extension_json(extension: Any) -> dict[str, Any]:
    """An extension whole: what is no text (DICOM, code 2) as base64."""
    raw = extension.content.rstrip(b"\x00")  # padded to 16 bytes
    out: dict[str, Any] = {"code": int(extension.get_code())}
    try:
        return out | {"content": raw.decode()}
    except UnicodeDecodeError:
        return out | {"base64": base64.b64encode(raw).decode()}


def in_words(img: Any, volume: Volume) -> dict[str, Any]:
    """What the header's codes mean, and what became of the values on the way."""
    header = img.header
    labels = nib.nifti1
    slope, inter = volume.scaling
    scaled = (slope, inter) != (1.0, 0.0)
    try:
        oblique = number(np.rad2deg(nib.affines.obliquity(np.asarray(img.affine))).max())
    except Exception:  # a singular affine
        oblique = None
    order = int(header["slice_code"])
    space, time = header.get_xyzt_units()
    said = {
        "sform": labels.xform_codes.label.get(int(header["sform_code"])),
        "qform": labels.xform_codes.label.get(int(header["qform_code"])),
        "obliquity_degrees": oblique,
        "space_unit": space,
        "time_unit": time,
        "encoded_axes": dict(zip(("frequency", "phase", "slice"), map(dim_axis, header.get_dim_info()))),
        "slice_order": labels.slice_order_codes.label.get(order) if order else None,
        "intent": intent_label(header),
        "datatype": labels.data_type_codes.label.get(int(header["datatype"])),
        "uploaded_as": str(volume.data.dtype),
        "scale_slope": slope if scaled else None,
        "scale_intercept": inter if scaled else None,
    }
    return {key: value for key, value in said.items() if value is not None}


def header_json(file: File, img: Any, volume: Volume, note: str | None) -> str:
    """Every header field (NIfTI-1 and -2 differ), the resolved affine and the extensions."""
    header = img.header
    payload: dict[str, Any] = {
        "source_file": file.name,
        "source_file_id": str(file.id),
        "format": type(img).__name__,
        "affine": jsonable(np.asarray(img.affine, dtype=float)),
        "axis_codes": list(axis_codes(img.affine)),
        "array_axes": {"z": "k", "y": "j", "x": "i"},
        "world_axes": {"z": "superior", "y": "anterior", "x": "right"},
        "header": {key: jsonable(header[key]) for key in header.keys()},
        "in_words": in_words(img, volume),
    }
    extensions = getattr(header, "extensions", None)
    if extensions:  # comments, AFNI's XML, DICOM, a sidecar
        payload["extensions"] = [extension_json(extension) for extension in extensions]
    if note:
        payload["placement_note"] = note
    return json.dumps(jsonable(payload))


def dim_axis(index: Any) -> str | None:
    """A ``dim_info`` index (0, 1, 2 = i, j, k) as this array's axis name."""
    return None if index is None else "xyz"[int(index)]


def spatial_unit(header: Any) -> tuple[str, str | None]:
    """The affine's output unit, and a note when mm had to be assumed (code 0 is common)."""
    known = SPATIAL_UNITS.get(header.get_xyzt_units()[0])
    if known is not None:
        return known, None
    return "millimeter", "no spatial units in the header — millimeters assumed"


def intent_label(header: Any) -> str | None:
    try:
        label = header.get_intent("label")[0]
    except Exception:
        return None
    return None if label in (None, "none", "") else str(label)


# ---------------------------------------------------------------------------
# The array
# ---------------------------------------------------------------------------


class _Scaled:
    """An ``ArrayProxy`` under its true output dtype.

    The proxy reports the on-disk dtype but applies ``scl_slope``/``scl_inter`` on read;
    dask would believe the former and truncate every scaled value.
    """

    def __init__(self, proxy: Any, dtype: Any) -> None:
        self._proxy = proxy
        self.dtype = np.dtype(dtype)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._proxy.shape)

    @property
    def ndim(self) -> int:
        return len(self._proxy.shape)

    def __getitem__(self, selection: Any) -> np.ndarray:
        return np.asanyarray(self._proxy[selection]).astype(self.dtype, copy=False)


def scaling(img: Any) -> tuple[float, float]:
    """``scl_slope``/``scl_inter``; a zero or NaN slope means unscaled."""
    slope = number(getattr(img.dataobj, "slope", None))
    inter = number(getattr(img.dataobj, "inter", None))
    if not slope:
        return 1.0, 0.0
    return slope, inter or 0.0


def lazy_array(img: Any) -> tuple[Any, tuple[float, float]]:
    """Native dtype when unscaled, float32 when scaled; one chunk per 3D volume."""
    import dask.array as da

    slope, inter = scaling(img)
    dtype = np.float32 if (slope, inter) != (1.0, 0.0) else img.dataobj.dtype
    shape = tuple(img.shape)
    chunks = tuple(shape[:3]) + (1,) * max(len(shape) - 3, 0)
    return da.from_array(_Scaled(img.dataobj, dtype), chunks=chunks), (slope, inter)


def rgb_channels(img: Any) -> np.ndarray | None:
    """RGB24/RGBA32 records as a trailing component axis (small files: materialised)."""
    if img.dataobj.dtype.names is None:
        return None
    record = np.asanyarray(img.dataobj)
    return np.stack([record[name] for name in record.dtype.names], axis=-1)


@dataclass(frozen=True)
class Volume:
    data: xr.DataArray
    extra_types: dict[str, str]
    implicit_rgb: bool  # packed RGB(A): display-referred, not contrast-stretched
    scaling: tuple[float, float]


def load_volume(img: Any) -> Volume:
    """The pixel data as a lazy ``(t, c, [u, v,] z, y, x)`` array, never permuted on disk.

    nibabel's ``i`` is fastest-varying and a renderer's ``x`` is, so ``i`` is named ``x``
    and the spatial axes are reversed here; `canonical` is stable within a group and
    will not do it.
    """
    stacked = rgb_channels(img)
    if stacked is not None:
        array = stacked
        names = list(NIFTI_DIM_NAMES[: stacked.ndim - 1]) + ["c"]
        implicit_rgb = stacked.shape[-1] >= 3
        scale = (1.0, 0.0)
    else:
        array, scale = lazy_array(img)
        names = list(NIFTI_DIM_NAMES[: array.ndim])
        implicit_rgb = False

    if len(names) > len(NIFTI_DIM_NAMES):
        raise ValueError(f"{array.ndim} dimensions is more than NIfTI's seven")

    data = xr.DataArray(array, dims=names)
    # Always three spatial axes (the affine has three columns), always a `c` for the
    # per-channel anchors; singleton t/u/v dropped so no one-stop slider appears.
    for axis in ("y", "z", "c"):
        if axis not in data.dims:
            data = data.expand_dims(axis)
    dropped = [d for d in ("t", "u", "v") if d in data.dims and data.sizes[d] == 1]
    if dropped:
        data = data.squeeze(dropped, drop=True)

    # dim6/dim7 mean nothing; INDEX keeps them out of the pyramid's halving.
    extra_types = {str(d): "INDEX" for d in data.dims if str(d) not in AXIS_TYPES}

    spatial = [d for d in WORLD_AXES if d in data.dims]
    data = data.transpose(*[d for d in data.dims if d not in spatial], *spatial)

    return Volume(
        data=canonical(data, types=extra_types),
        extra_types=extra_types,
        implicit_rgb=implicit_rgb,
        scaling=scale,
    )


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def world_affine(affine: Any) -> list[list[float]]:
    """The 4x4 NIfTI affine as the 3x4 ``[P M P | P t]`` over ``(z, y, x) -> (S, A, R)``."""
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4):
        raise ValueError(f"A NIfTI affine is 4x4, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("The affine has non-finite entries")
    linear = REVERSE @ matrix[:3, :3] @ REVERSE
    translation = REVERSE @ matrix[:3, 3]
    return np.hstack([linear, translation[:, None]]).tolist()


@dataclass(frozen=True)
class Placement:
    space: str | None  # None: not placed into a physical space
    unit: str
    affine: list[list[float]] | None
    scale: dict[str, float] | None
    note: str | None
    reference: str | None = None


def unit_symbol(unit: str) -> str:
    return SPATIAL_SYMBOLS.get(unit, unit)


def placement(img: Any, file: File, world_name: str) -> Placement:
    """sform/qform set: the full affine into that named space. Else voxel size alone,
    into a space of the file's own. No usable voxel size: not placed (a made-up 1 mm
    would sit beside calibrated volumes)."""
    header = img.header
    unit, unit_note = spatial_unit(header)

    code = int(header["sform_code"]) or int(header["qform_code"])
    label = nib.nifti1.xform_codes.label.get(code) if code else None

    if label in XFORM_SPACES:
        try:
            affine = world_affine(img.affine)
        except ValueError as exc:
            return Placement(None, unit, None, None, f"unusable affine: {exc}")
        return Placement(
            space=world_name or f"{XFORM_SPACES[label]} ({unit_symbol(unit)}, RAS)",
            unit=unit,
            affine=affine,
            scale=None,
            note=unit_note,
            reference=GLOBAL_XFORM_REFERENCES.get(label),
        )

    # `get_zooms` has one entry per declared dim; a 2D file is a one-unit slice.
    stated = [number(z) for z in header.get_zooms()[:3]]
    zooms = stated + [1.0] * (3 - len(stated))
    if any(z is None or z <= 0 for z in zooms):
        return Placement(
            None, unit, None, None,
            "no usable voxel size and no spatial transform — not placed",
        )  # fmt: skip

    return Placement(
        space=world_name or f"{file.name} (voxel scaled)",
        unit=unit,
        affine=None,
        scale=dict(zip(WORLD_AXES, [zooms[2], zooms[1], zooms[0]])),
        note="; ".join(
            filter(None, [unit_note, "no sform or qform — placed by voxel size alone"])
        ),
    )


def place(dataset: ArrayDataset, world: Any, plan: Placement) -> None:
    """`register` for a scale; an explicit AFFINE edge otherwise (register has no rotation)."""
    if plan.affine is None:
        world.register(dataset, validity=PlacementValidity.INFERRED, scale=plan.scale)
        return
    intrinsic = dataset.intrinsic_system
    if intrinsic is None:
        raise ValueError("The dataset has no intrinsic coordinate system to place")
    intrinsic.transform_to(
        world,
        kind="BY_DIMENSION",
        parts=[
            DimensionPartInput(
                kind=PartKind.AFFINE,
                input_axes=WORLD_AXES,
                output_axes=WORLD_AXES,
                affine=plan.affine,
            )
        ],
        name=f"{dataset.name} -> {world.name}",
    )


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------


def is_calculated(img: Any, volume: Volume) -> bool:
    """A statistic, a vector, labels or a colour: no scanner read these values."""
    return volume.implicit_rgb or intent_label(img.header) not in (None, "time series")


def origin_anchor(volume: Volume, file: File) -> CoordinateAnchorInput:
    # Named after the file: `descrip` holds toolchain strings, not a title.
    return CoordinateAnchorInput(
        axis_anchors=tuple(AxisAnchorInput(axis=str(d), value=0) for d in volume.data.dims),
        label=LabelInput(label=file.name),
    )


def keep_records(
    mikro: Mikro,
    file: File,
    img: Any,
    volume: Volume,
    plan: Placement,
    sidecar: File | None,
    beside: dict[str, Any] | None,
) -> None:
    """What a file says is kept with that file: the header with the NIfTI, the BIDS JSON with
    the sidecar. The dataset reaches both over its source files and carries no copy."""
    mikro.set_file_metadata(
        file=file.id, format="nifti", metadata_string=header_json(file, img, volume, plan.note)
    )
    if sidecar is not None and beside is not None:
        mikro.set_file_metadata(
            file=sidecar.id, format="bids", metadata_string=json.dumps(jsonable(beside))
        )


def read_sidecar(sidecar: File | None) -> dict[str, Any] | None:
    if sidecar is None:
        return None
    with sidecar.as_path() as path, open(path) as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"{sidecar.name} is not a BIDS sidecar: its JSON is not an object")
    return loaded


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------


def channel_label(index: int, total: int, intent: str | None, implicit_rgb: bool) -> str:
    if implicit_rgb:
        return ("Red", "Green", "Blue", "Alpha")[index] if index < 4 else f"Sample {index}"
    if total == 1:
        return intent.capitalize() if intent else "Value"
    if intent in ("vector", "displacement vector", "dimless vector") and total == 3:
        return f"{'xyz'[index]} component"
    if intent:
        return f"{intent} {index}"
    return f"Component {index}"


def channel_color(index: int, total: int, implicit_rgb: bool) -> tuple[int, int, int, int]:
    if implicit_rgb:
        return rgba(((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255))[index % 4])
    if total == 1:
        return rgba((255, 255, 255))
    return rgba(FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def channel_colormap(intent: str | None, total: int, implicit_rgb: bool) -> ColorMap:
    if not implicit_rgb and total == 1 and intent in STATISTICAL_INTENTS:
        return ColorMap.INFERNO
    return ColorMap.INTENSITY


@dataclass(frozen=True)
class ChannelSpec:
    index: int
    label: str
    color: tuple[int, int, int, int]
    colormap: ColorMap
    histogram: ValueHistogramInput
    clim: tuple[float, float]


def display_window(header: Any) -> tuple[float, float] | None:
    """``cal_min``/``cal_max``, the writer's own window; unset is 0/0 or NaN."""
    low, high = number(header["cal_min"]), number(header["cal_max"])
    if low is None or high is None or high <= low:
        return None
    return low, high


def channel_specs(volume: Volume, pyramid: Sequence[xr.DataArray], img: Any) -> list[ChannelSpec]:
    data = volume.data
    total = data.sizes["c"]
    intent = intent_label(img.header)
    window = display_window(img.header)
    specs: list[ChannelSpec] = []
    for index in range(total):
        slice_ = data.isel(c=index)
        if slice_.nbytes > HISTOGRAM_BUDGET_BYTES and len(pyramid) > 1:
            slice_ = pyramid[-1].isel(c=index)
        histogram = ValueHistogramInput.from_array(slice_)
        if volume.implicit_rgb:
            clim = (0.0, 255.0)
        elif window is not None:
            clim = window
        else:
            clim = (
                histogram.p1 if histogram.p1 is not None else histogram.min,
                histogram.p99 if histogram.p99 is not None else histogram.max,
            )
        specs.append(
            ChannelSpec(
                index=index,
                label=channel_label(index, total, intent, volume.implicit_rgb),
                color=channel_color(index, total, volume.implicit_rgb),
                colormap=channel_colormap(intent, total, volume.implicit_rgb),
                histogram=histogram,
                clim=(float(clim[0]), float(clim[1])),
            )
        )
    return specs


def channel_anchors(
    specs: Sequence[ChannelSpec], means: ValueMeaningInput | None = None
) -> list[CoordinateAnchorInput]:
    return [
        CoordinateAnchorInput(
            axis_anchors=(AxisAnchorInput(axis="c", value=spec.index),),
            value_histogram=spec.histogram,
            label=LabelInput(label=spec.label),
            meaning=means,
        )
        for spec in specs
    ]


# ---------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------


def author_layers(
    mikro: Mikro,
    dataset: ArrayDataset,
    scene: Any,
    specs: Sequence[ChannelSpec],
    is_volume: bool,
    projection: ProjectionMode,
    implicit_rgb: bool,
) -> int:
    """One layer per channel; a packed RGB(A) pixel is one layer over its first three
    components (alpha is not a colour). Returns the layer count."""
    if implicit_rgb:
        if is_volume:  # an RGB layer has no projection mode: a render graph says it
            mikro.create_layer(
                lens=dataset.lens().id,
                scene=scene.id,
                render_graph=composite_graph(
                    [
                        {
                            "lens": dataset.lens(c=index).id,
                            "color": rgba(primary),
                            "colormap": ColorMap.INTENSITY,
                            "clim_min": 0.0,
                            "clim_max": 255.0,
                            "mode": projection,
                        }
                        for index, primary in enumerate(RGB_PRIMARIES)
                    ]
                ),
                blending=Blending.ADDITIVE,
                visible=True,
                order=0,
            )
        else:
            mikro.create_rgb_layer(
                lens=dataset.lens().id,
                scene=scene.id,
                red_lens=dataset.lens(c=0).id,
                green_lens=dataset.lens(c=1).id,
                blue_lens=dataset.lens(c=2).id,
                clim_min=0.0,
                clim_max=255.0,
                visible=True,
                order=0,
            )
        return 1

    for spec in specs:
        common = dict(
            lens=dataset.lens(c=spec.index).id,
            scene=scene.id,
            colormap=spec.colormap,
            color=spec.color,
            clim_min=spec.clim[0],
            clim_max=spec.clim[1],
            blending=Blending.ADDITIVE,
            visible=True,
            order=spec.index,
        )
        if is_volume:
            mikro.create_volume_layer(mode=projection, **common)
        else:
            mikro.create_intensity_layer(**common)
    return len(specs)


def compose_scene(
    mikro: Mikro,
    name: str,
    system: Any,
    dataset: ArrayDataset,
    specs: Sequence[ChannelSpec],
    is_volume: bool,
    projection: ProjectionMode,
    implicit_rgb: bool,
) -> Scene:
    scene = mikro.create_scene(
        name=name,
        coordinate_system=system.id,
        blending=Blending.ADDITIVE,
        preferred_view=PreferredView.THREE_D if is_volume else PreferredView.TWO_D,
    )
    layers = author_layers(mikro, dataset, scene, specs, is_volume, projection, implicit_rgb)
    mikro.set_lens_default_scene(lens=dataset.lens().id, scene=scene.id)
    logger.info("Scene %s: %s layer(s)", scene.id, layers)
    return scene


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


def open_nifti(path: str) -> Any:
    """Lazy: the header is read, the pixels are not."""
    img = nib.load(path)
    if not hasattr(img, "affine") or not hasattr(img.header, "get_xyzt_units"):
        raise ValueError(f"{path} opened as {type(img).__name__}, not a NIfTI image")
    return img


@app.action(
    name="Convert NIfTI file to Dataset",
    description=(
        "Read a NIfTI file (.nii, .nii.gz) and upload it as a pyramided dataset, with "
        "its full header and how it was recorded, placed into its anatomical space by the "
        "file's affine, obliquity included."
    ),
    collections=["conversion"],
    logo=logo_of("convert_nifti_file_to_dataset"),
)
def convert_nifti_file_to_dataset(
    file: Annotated[File, Requires(key=EXTENSION, operator=DescriptorOperator.IN, value=["nii", "nii.gz"])],
    mikro: Mikro,
    task: Task,
    levels: int = 6,
    method: str = "mean",
    stage_scene: bool = True,
    projection: str = "mip",
    world_name: str = "",
    modality: str = "mr",
    sidecar: File | None = None,
) -> ArrayDataset:
    """Convert a NIfTI file into one dataset, placed by its affine.

    Args:
        file: The .nii or .nii.gz to read.
        levels: Pyramid levels, full resolution included.
        method: Downsampling reduction (max, mean, sum, min, nearest); mean suits anatomy.
        stage_scene: Compose a scene over the placement.
        projection: mip, attenuated_mip, volume or isosurface.
        world_name: Name of the space, overriding the header's ("MNI152 (mm, RAS)").
        modality: What scanned it (mr, ct, none): none keeps the header and says nothing of a scanner.
            A sidecar that names its modality wins over mr and ct.
        sidecar: The BIDS JSON beside the file (dcm2niix's scan.json): field strength, TE, flip
            angle, coils and the rest of what the NIfTI header dropped.
    """
    assert file.store, "No file provided"
    if method not in REDUCTIONS:
        raise ValueError(f"Unknown reduction {method!r}")
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality {modality!r}; pick one of {', '.join(MODALITIES)}")
    if projection not in PROJECTIONS:
        raise ValueError(f"Unknown projection {projection!r}; pick one of {', '.join(PROJECTIONS)}")

    task.progress(0, "Downloading file")
    # Named after file.name (nibabel dispatches on .nii.gz). Everything that reads the
    # lazy array stays inside: a .nii is memmapped until the upload forces it.
    with file.as_path() as path:
        task.progress(5, "Reading the header")
        img = open_nifti(path)
        plan = placement(img, file, world_name)
        if plan.note:
            logger.info("%s: %s", file.name, plan.note)

        volume = load_volume(img)
        beside = read_sidecar(sidecar)
        facts = facts_of(img, beside)
        calculated = is_calculated(img, volume)
        sizes = {str(axis): size for axis, size in volume.data.sizes.items()}
        how = recorded(sizes, facts, modality, calculated=calculated)
        data = volume.data
        is_volume = data.sizes.get("z", 1) > 1

        task.progress(25, f"Building {levels} pyramid levels")
        pyramid = build_pyramid(data, levels=levels, method=method, types=volume.extra_types)

        task.progress(50, "Summarising channels")
        specs = channel_specs(volume, pyramid, img)

        task.progress(60, f"Uploading {data.dims} {tuple(data.shape)}")
        keep_records(mikro, file, img, volume, plan, sidecar, beside)
        dataset = mikro.create_array_dataset(
            data=pyramid[0],
            scales=scales_from(pyramid, method),
            name=file.name,
            axes=axes_for(data, types=volume.extra_types, long_names=AXIS_LONG_NAMES),
            anchors=[
                origin_anchor(volume, file),
                *channel_anchors(specs, None if calculated else meaning(facts, modality)),
            ],
            recorded_with=how.recorded_with,
            recording=how.recording,
            started_at=how.started_at,
            stated=how.stated,
            source_files=[
                SourceFileInput(
                    file=file.id,
                    # scl_slope/scl_inter applied: the values are no longer the file's.
                    value_relation=(
                        ValueRelation.IDENTICAL
                        if volume.scaling == (1.0, 0.0)
                        else ValueRelation.TRANSFORMED
                    ),
                ),
                # Says how it was scanned and holds no values of it.
                *([SourceFileInput(file=sidecar.id)] if sidecar is not None else []),
            ],
        )

    world = None
    if plan.space is not None:
        task.progress(90, f"Placing into {plan.space}")
        world = space_3d(mikro, plan.space, unit=plan.unit, axes=WORLD_AXES, reference=plan.reference)
        if plan.reference in TEMPLATE_REFERENCES:
            ensure_template(mikro, world, plan.reference)
        place(dataset, world, plan)

    if stage_scene:
        system = world if world is not None else dataset.intrinsic_system
        if system is None:
            logger.warning("%s has no coordinate system; no scene", file.name)
        else:
            task.progress(95, "Composing the scene")
            compose_scene(
                mikro, file.name, system, dataset, specs, is_volume,
                PROJECTIONS[projection], volume.implicit_rgb,
            )  # fmt: skip

    task.progress(100, f"Converted {file.name}")
    return dataset


if __name__ == "__main__":
    run(app)
