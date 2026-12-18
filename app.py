"""Convert a NIfTI file into one pyramided ``ArrayDataset``, placed by its own affine.

The voxel grid is uploaded as stored, never reoriented: ``dim_info``/``slice_start`` index
it, and orientation (oblique included) lives on a BY_DIMENSION affine edge into the world.
"""

from __future__ import annotations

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
    AcquisitionMetadataInput,
    ArrayDataset,
    AxisAnchorInput,
    AxisType,
    Blending,
    ColorMap,
    CoordinateAnchorInput,
    CtStateInput,
    DeviceStateInput,
    DimensionPartInput,
    File,
    LabelInput,
    MrAcquisitionKind,
    MrEncodingAxisInput,
    MrScanningSequence,
    MrStateInput,
    PartKind,
    PlacementValidity,
    PreferredView,
    ProjectionMode,
    Scene,
    SettingInput,
    SourceFileInput,
    ValueHistogramInput,
    ValueRelation,
)
from mikro.arkitekt.specs import EXTENSION
from mikro.inputs.render import FALLBACK_COLORS, RGB_PRIMARIES, composite_graph, rgba
from mikro.pyramid import axes_for

from converter_metadata import device, devices, setting, settings, text
from logos import declare_logos, logo_of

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
TEMPORAL_UNITS = {"sec": "s", "msec": "ms", "usec": "us"}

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

# NIfTI names no modality, so the caller does; "none" records the header only.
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


def qty(value: Any, symbol: str | None) -> str | None:
    magnitude = number(value)
    if magnitude is None or symbol is None:
        return None
    return f"{magnitude:g} {symbol}"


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
    return value


def axis_codes(affine: Any) -> tuple[str, ...]:
    """The anatomical direction of each voxel axis (i, j, k), e.g. ('R', 'A', 'S')."""
    try:
        return tuple(nib.aff2axcodes(np.asarray(affine, dtype=float)))
    except Exception:  # a singular affine has no orientation
        return ()


def header_json(file: File, img: Any, note: str | None, sidecar: dict[str, Any] | None = None) -> str:
    """Every header field (NIfTI-1 and -2 differ), the resolved affine and extensions."""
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
    }
    extensions = getattr(header, "extensions", None)
    if extensions:  # BIDS sidecars, DICOM remnants, AFNI
        payload["extensions"] = [
            {"code": int(ext.get_code()), "content": text(ext.get_content())}
            for ext in extensions
        ]
    if note:
        payload["placement_note"] = note
    if sidecar:
        payload["sidecar"] = jsonable(sidecar)
    return json.dumps(payload)


def descrip_settings(header: Any) -> list[SettingInput]:
    """``descrip`` split on ``key=value;`` (dcm2niix: ``TE=30;Time=12.00``), else kept whole."""
    rendered = text(header["descrip"])
    if not rendered:
        return []
    pairs = [part for part in rendered.split(";") if "=" in part]
    if not pairs:
        return settings(setting("description", string=rendered))
    return settings(
        *(
            setting(key.strip().lower(), string=value.strip())
            for key, value in (part.split("=", 1) for part in pairs)
            if key.strip() and value.strip()
        )
    )


def spatial_unit(header: Any) -> tuple[str, str | None]:
    """The affine's output unit, and a note when mm had to be assumed (code 0 is common)."""
    known = SPATIAL_UNITS.get(header.get_xyzt_units()[0])
    if known is not None:
        return known, None
    return "millimeter", "no spatial units in the header — millimeters assumed"


def temporal_symbol(header: Any) -> str | None:
    """No default: dim4 may also be hz/ppm/rads."""
    return TEMPORAL_UNITS.get(header.get_xyzt_units()[1])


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
# Scanner state (NIfTI names no modality; MR is what the header's fields describe)
# ---------------------------------------------------------------------------


def dim_axis(index: Any) -> str | None:
    """A ``dim_info`` index (0, 1, 2 = i, j, k) as this array's axis name."""
    if index is None:
        return None
    return ("x", "y", "z")[int(index)] if 0 <= int(index) <= 2 else None


def orientation_state(img: Any, plan: Placement) -> DeviceStateInput | None:
    header = img.header
    codes = axis_codes(img.affine)
    obliquity = None
    try:
        obliquity = number(np.rad2deg(nib.affines.obliquity(np.asarray(img.affine))).max())
    except Exception:
        pass
    return device(
        "orientation",
        "orientation",
        setting("sform", string=nib.nifti1.xform_codes.label.get(int(header["sform_code"]))),
        setting("qform", string=nib.nifti1.xform_codes.label.get(int(header["qform_code"]))),
        setting("voxel axes (i, j, k)", string="".join(codes) if codes else None),
        setting("obliquity", quantity=qty(obliquity, "degree")),
        setting("placement", string=plan.note or plan.space),
    )


def acquisition_state(img: Any, file: File, data: xr.DataArray) -> DeviceStateInput | None:
    header = img.header
    seconds = temporal_symbol(header)
    freq = header.get_dim_info()[0]
    slice_code = int(header["slice_code"])
    timed = "t" in data.dims
    return device(
        "acquisition",
        "acquisition",
        setting("source file", string=file.name),
        setting("source file id", string=str(file.id)),
        setting("frames", number=float(data.sizes["t"]) if timed else None),
        setting("time offset", quantity=qty(header["toffset"] or None, seconds)),
        setting("slice duration", quantity=qty(header["slice_duration"] or None, seconds)),
        setting(
            "slice order",
            string=nib.nifti1.slice_order_codes.label.get(slice_code) if slice_code else None,
        ),
        setting("frequency encoding axis", string=dim_axis(freq)),
        *descrip_settings(header),
    )


def encoding_state(img: Any, volume: Volume) -> DeviceStateInput | None:
    """Recorded because the scaling was applied: the upload is ``slope * raw + inter``."""
    header = img.header
    slope, inter = volume.scaling
    scaled = (slope, inter) != (1.0, 0.0)
    return device(
        "encoding",
        "encoding",
        setting("datatype", string=nib.nifti1.data_type_codes.label.get(int(header["datatype"]))),
        setting("bits per voxel", number=number(header["bitpix"])),
        setting("uploaded as", string=str(volume.data.dtype)),
        setting("scale slope", number=slope if scaled else None),
        setting("scale intercept", number=inter if scaled else None),
        setting("intent", string=intent_label(header)),
        setting("intent name", string=text(header["intent_name"])),
    )


def encoding_axis(index: Any, data: xr.DataArray) -> MrEncodingAxisInput | None:
    """``dim_info`` names the axis only; the header has no polarity, so `reversed` is left unset."""
    axis = dim_axis(index)
    return MrEncodingAxisInput(axis=axis) if axis in data.dims else None


def descrip_number(header: Any, key: str) -> float | None:
    """A dcm2niix ``descrip`` value (``TE=30;Time=12.00;mb=4``) as a number."""
    for item in descrip_settings(header):
        if item.name == key:
            try:
                return float(item.text or "")
            except ValueError:
                return None
    return None


def file_devices(img: Any, plan: Placement, volume: Volume, file: File) -> list[DeviceStateInput]:
    return devices(
        acquisition_state(img, file, volume.data),
        encoding_state(img, volume),
        orientation_state(img, plan),
    )


# A BIDS sidecar (dcm2niix's scan.json) holds what the NIfTI header dropped. Times are
# seconds, the field tesla, the frequency MHz, angles degrees; i/j/k are x/y/z here.
BIDS_AXES = {"i": "x", "j": "y", "k": "z"}
BIDS_SEQUENCES = {
    "SE": MrScanningSequence.SPIN_ECHO,
    "IR": MrScanningSequence.INVERSION_RECOVERY,
    "GR": MrScanningSequence.GRADIENT_RECALLED,
    "EP": MrScanningSequence.ECHO_PLANAR,
    "RM": MrScanningSequence.RESEARCH,
}
BIDS_MR_DEVICES = {
    "scanner": ("Manufacturer", "ManufacturersModelName", "DeviceSerialNumber", "SoftwareVersions", "StationName"),
    "receive coil": ("ReceiveCoilName", "ReceiveCoilActiveElements", "CoilCombinationMethod"),
    "transmit coil": ("TransmitCoilName",),
    "sequence": ("SequenceVariant", "ScanOptions", "PulseSequenceDetails", "PartialFourier", "PixelBandwidth", "EchoTrainLength", "EffectiveEchoSpacing"),
}  # fmt: skip
BIDS_CT_DEVICES = {
    "scanner": ("Manufacturer", "ManufacturersModelName", "DeviceSerialNumber", "SoftwareVersions", "StationName"),
    "tube": ("FilterType", "FocalSpots"),
    "reconstruction": ("ReconstructionDiameter", "DataCollectionDiameter", "ImageType"),
}  # fmt: skip


def bids_devices(sidecar: dict[str, Any], groups: dict[str, tuple[str, ...]]) -> list[DeviceStateInput]:
    def one(key: str) -> SettingInput | None:
        value = sidecar.get(key)
        if isinstance(value, bool):
            return setting(key, flag=value)
        if isinstance(value, (int, float)):
            return setting(key, number=number(value))
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(item) for item in value)
        return setting(key, string=text(value))

    return devices(*(device(label, label, *(one(key) for key in keys)) for label, keys in groups.items()))


def bids_axis(code: Any, data: xr.DataArray) -> MrEncodingAxisInput | None:
    """``"j-"`` is the y axis, traversed against its index order."""
    axis = BIDS_AXES.get(str(code or "")[:1])
    if axis not in data.dims:
        return None
    return MrEncodingAxisInput(axis=axis, reversed=str(code).endswith("-"))


def bids_mr(sidecar: dict[str, Any], data: xr.DataArray) -> dict[str, Any]:
    """The MR facts a sidecar states, as `MrStateInput` fields; absent keys stay absent."""
    codes = sidecar.get("ScanningSequence") or []
    if isinstance(codes, str):
        codes = codes.replace("\\", "_").split("_")
    kind = {"2D": MrAcquisitionKind.TWO_D, "3D": MrAcquisitionKind.THREE_D}
    facts = {
        "field_strength": qty(sidecar.get("MagneticFieldStrength"), "T"),
        "imaging_frequency": qty(sidecar.get("ImagingFrequency"), "MHz"),
        "sequence": tuple(BIDS_SEQUENCES[c] for c in codes if c in BIDS_SEQUENCES) or None,
        "sequence_name": text(sidecar.get("PulseSequenceName") or sidecar.get("SequenceName")),
        "acquisition": kind.get(str(sidecar.get("MRAcquisitionType"))),
        "repetition_time": qty(sidecar.get("RepetitionTime"), "s"),
        "echo_time": qty(sidecar.get("EchoTime"), "s"),
        "inversion_time": qty(sidecar.get("InversionTime"), "s"),
        "flip_angle": qty(sidecar.get("FlipAngle"), "deg"),
        "phase_encoding": bids_axis(sidecar.get("PhaseEncodingDirection"), data),
        "slice_encoding": bids_axis(sidecar.get("SliceEncodingDirection"), data),
        "total_readout_time": qty(sidecar.get("TotalReadoutTime"), "s"),
        "in_plane_acceleration": number(sidecar.get("ParallelReductionFactorInPlane")),
        "multiband_factor": int(sidecar["MultibandAccelerationFactor"]) if sidecar.get("MultibandAccelerationFactor") else None,
    }  # fmt: skip
    return {key: value for key, value in facts.items() if value is not None}


def bids_ct(sidecar: dict[str, Any]) -> dict[str, Any]:
    """The CT facts a dcm2niix sidecar states, under the DICOM keyword it kept."""
    facts = {
        "tube_voltage": qty(sidecar.get("XRayTubeVoltage") or sidecar.get("KVP"), "kV"),
        "tube_current": qty(sidecar.get("XRayTubeCurrent"), "mA"),
        "exposure_time": qty(sidecar.get("ExposureTime"), "s"),
        "exposure": qty(sidecar.get("XRayExposure"), "mA*s"),
        "slice_thickness": qty(sidecar.get("SliceThickness"), "mm"),
        "convolution_kernel": text(sidecar.get("ConvolutionKernel")),
        "gantry_tilt": qty(sidecar.get("GantryDetectorTilt"), "deg"),
        "pitch": number(sidecar.get("SpiralPitchFactor")),
        "dose_index": qty(sidecar.get("CTDIvol"), "mGy"),
        "contrast_agent": text(sidecar.get("ContrastBolusAgent")),
    }
    return {key: value for key, value in facts.items() if value is not None}


def mr_state(
    img: Any, plan: Placement, volume: Volume, file: File, sidecar: dict[str, Any] | None = None
) -> MrStateInput:
    """Header facts, overridden by the sidecar's. Geometry is the affine edge: no origin, no voxel size."""
    header = img.header
    seconds = temporal_symbol(header)
    _, phase, slice_axis = header.get_dim_info()
    echo = descrip_number(header, "te")  # dcm2niix writes milliseconds
    multiband = descrip_number(header, "mb")
    facts: dict[str, Any] = {
        # pixdim[4] is a repetition time only when the fourth dimension is time.
        "repetition_time": qty(header["pixdim"][4] or None, seconds) if "t" in volume.data.dims else None,
        "echo_time": qty(echo, "ms"),
        "phase_encoding": encoding_axis(phase, volume.data),
        "slice_encoding": encoding_axis(slice_axis, volume.data),
        "multiband_factor": int(multiband) if multiband else None,
    }
    facts.update(bids_mr(sidecar or {}, volume.data))
    return MrStateInput(
        **facts,
        devices=[*file_devices(img, plan, volume, file), *bids_devices(sidecar or {}, BIDS_MR_DEVICES)],
    )


def ct_state(
    img: Any, plan: Placement, volume: Volume, file: File, sidecar: dict[str, Any] | None = None
) -> CtStateInput:
    """The header carries no tube or reconstruction facts: those come from the sidecar."""
    return CtStateInput(
        **bids_ct(sidecar or {}),
        devices=[*file_devices(img, plan, volume, file), *bids_devices(sidecar or {}, BIDS_CT_DEVICES)],
    )


def origin_anchor(volume: Volume, file: File) -> CoordinateAnchorInput:
    # Named after the file: `descrip` holds toolchain strings, not a title.
    return CoordinateAnchorInput(
        axis_anchors=tuple(AxisAnchorInput(axis=str(d), value=0) for d in volume.data.dims),
        label=LabelInput(label=file.name),
    )


def acquisition_anchor(
    volume: Volume,
    img: Any,
    file: File,
    plan: Placement,
    modality: str = "mr",
    sidecar: dict[str, Any] | None = None,
) -> CoordinateAnchorInput:
    """True of the whole dataset, so pinned to nothing."""
    return CoordinateAnchorInput(
        axis_anchors=(),
        acquisition_metadata=AcquisitionMetadataInput(
            metadata_string=header_json(file, img, plan.note, sidecar)
        ),
        mr=mr_state(img, plan, volume, file, sidecar) if modality == "mr" else None,
        ct=ct_state(img, plan, volume, file, sidecar) if modality == "ct" else None,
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


def channel_anchors(specs: Sequence[ChannelSpec]) -> list[CoordinateAnchorInput]:
    return [
        CoordinateAnchorInput(
            axis_anchors=(AxisAnchorInput(axis="c", value=spec.index),),
            value_histogram=spec.histogram,
            label=LabelInput(label=spec.label),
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
        "its full header, acquisition and encoding state, placed into its anatomical "
        "space by the file's affine, obliquity included."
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
        modality: What scanned it (mr, ct, none): which scanner state the header is recorded as.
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
        data = volume.data
        is_volume = data.sizes.get("z", 1) > 1

        task.progress(25, f"Building {levels} pyramid levels")
        pyramid = build_pyramid(data, levels=levels, method=method, types=volume.extra_types)

        task.progress(50, "Summarising channels")
        specs = channel_specs(volume, pyramid, img)

        task.progress(60, f"Uploading {data.dims} {tuple(data.shape)}")
        dataset = mikro.create_array_dataset(
            data=pyramid[0],
            scales=scales_from(pyramid, method),
            name=file.name,
            axes=axes_for(data, types=volume.extra_types, long_names=AXIS_LONG_NAMES),
            anchors=[
                acquisition_anchor(volume, img, file, plan, modality, read_sidecar(sidecar)),
                origin_anchor(volume, file),
                *channel_anchors(specs),
            ],
            source_files=[
                SourceFileInput(
                    file=file.id,
                    # scl_slope/scl_inter applied: the values are no longer the file's.
                    value_relation=(
                        ValueRelation.IDENTICAL
                        if volume.scaling == (1.0, 0.0)
                        else ValueRelation.TRANSFORMED
                    ),
                )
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
