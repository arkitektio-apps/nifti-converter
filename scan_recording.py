"""How a volume was recorded: the scanner's parts, and what they did.

As the DICOM converter says it, from what is left of the header once a scan is a NIfTI file. The
image's own axes were calculated (a RECONSTRUCTION), and inside it:

    MR 2D   volumes > averages > repetitions, one per TR > slices > pulses, one read per echo
    MR 3D   volumes > averages > repetitions, one per TR > pulses, one read per echo
    CT      volumes > slices > one read of all projections; a spiral has no slices of its own

Whether slices or a slab were excited is often not in the file: then nothing is said of ``z``.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from kanne.scalars import is_arbitrary_unit, parse_dimension, parse_unit
from mikro.api.schema import (
    ClaimInput,
    ClaimKind,
    CoilInput,
    CoilNominalInput,
    ConsoleInput,
    ConstantValueInput,
    DetectorInput,
    FieldEdgeInput,
    GantryInput,
    GradientInput,
    HoldInput,
    HoldRole,
    KnownBy,
    MagnetInput,
    MagnetNominalInput,
    MrNucleus,
    RadioEdgeInput,
    RawAxisInput,
    ReadInput,
    ReconstructedBy,
    ReconstructionInput,
    RecordedWithInput,
    SampleInput,
    StageInput,
    ValueMeaningInput,
    ValueQuantity,
    XrayEdgeInput,
    XrayTubeInput,
)

from facts import Facts, began, modality_of
from recorded import (
    IN_TURN,
    MAX_LISTED,
    MEAN,
    UNKNOWN,
    Block,
    Fields,
    Set,
    Value,
    around,
    constant,
    grouped,
    kinds_of,
    listed,
    over,
    repeated,
    seconds,
    settings,
    slug,
    word,
)

logger = logging.getLogger(__name__)

FOURIER, PROJECTION = ReconstructedBy.FOURIER, ReconstructedBy.PROJECTION


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: RecordedWithInput | None = None
    recording: Block | ReconstructionInput | None = None
    started_at: datetime.datetime | None = None
    stated: tuple[ClaimInput, ...] | None = None


#: What says something of a scan. A template's voxel grid and a caller's "mr" do not.
MR_SAID = {
    "MagneticFieldStrength", "ImagingFrequency", "RepetitionTime", "EchoTime", "InversionTime",
    "FlipAngle", "PhaseEncodingAxis", "PhaseEncodingDirection", "ScanningSequence",
    "MRAcquisitionType", "SliceTiming", "Manufacturer",
    "PulseSequenceName", "SequenceName", "VolumeTiming",
}  # fmt: skip
CT_SAID = {
    "XRayTubeCurrent", "XRayTubeVoltage", "KVP", "XRayExposure", "ExposureTime", "ConvolutionKernel",
    "Manufacturer", "GantryDetectorTilt", "SpiralPitchFactor", "CTDIvol",
}  # fmt: skip


def recorded(sizes: Mapping[str, int], facts: Facts, modality: str, *, calculated: bool = False) -> Recorded:
    """``sizes``: of the dataset. ``modality``: what the caller took it for. ``calculated``: its
    values are a statistic, a vector or a colour, which no scanner read."""
    kind = modality_of(facts, modality)
    said = facts.said.keys()
    # A time series is taken for what the caller says it is.
    if kind == "mr" and (MR_SAID & said or (facts.step and not calculated)):
        scanner = _scanner(facts)
        block = None if calculated else _mr(sizes, facts, kinds_of(scanner))
        return Recorded(scanner, block, began(facts), _mr_claims(facts))
    if kind == "ct" and CT_SAID & said:
        scanner = _ct_scanner(facts)
        block = None if calculated else _ct(sizes, facts, kinds_of(scanner))
        return Recorded(scanner, block, began(facts), _ct_claims(facts))
    return Recorded()


# ---- Small spellings ----


def qty(value: float | None, unit: str) -> str | None:
    # 15 digits: `:g` alone keeps six, and a scanner frequency has nine.
    return None if value is None else f"{value:.15g} {unit}"


def _value(facts: Facts, key: str, said: str | None) -> Value:
    """A quantity, with why it is so where the header only let it be worked out."""
    why = facts.why.get(key)
    if said is None or why is None:
        return constant(said)
    return ConstantValueInput(quantity=said, known_by=KnownBy.INFERRED, reason=why)


def _time(facts: Facts, key: str) -> Value:
    value = facts.positive(key)
    return _value(facts, key, seconds(value))


def _claim(kind: ClaimKind, value: Value, **more: Any) -> list[ClaimInput]:
    return [] if value is None else [ClaimInput(kind=kind, value=value, **more)]


def _held(fields: Fields, named: Fields | None = None) -> Fields:
    """A part's settings, less those nobody said."""
    own = {name: constant(value) for name, value in fields.items() if value is not None}
    more = {name: constant(value) for name, value in (named or {}).items() if value is not None}
    return own | ({"named": more} if more else {})


# ---- The MR scanner ----


def _coil(name: str | None, otherwise: str) -> str:
    return f"coil-{slug(name) or 'unnamed'}" if name else otherwise


def _coils(facts: Facts) -> tuple[tuple[str, str | None], tuple[str, str | None]]:
    """The transmit and the receive coil: their ids, and what they are called."""
    sends, hears = facts.text("TransmitCoilName"), facts.text("ReceiveCoilName")
    if hears is None and not _is_siemens(facts):
        hears = facts.text("CoilString")  # Siemens lists the elements there
    return (_coil(sends, "transmit"), sends), (_coil(hears, "receive"), hears)


def _is_siemens(facts: Facts) -> bool:
    return (facts.text("Manufacturer") or "").lower().startswith("siemens")


def _console(facts: Facts) -> ConsoleInput:
    return ConsoleInput(
        id="scanner",
        manufacturer=facts.text("Manufacturer"),
        model=facts.text("ManufacturersModelName"),
        serial_number=facts.text("DeviceSerialNumber"),
    )


def _scanner(facts: Facts) -> RecordedWithInput:
    """A coil nobody names is there all the same: something transmitted, and something listened."""
    (sends, sending), (hears, hearing) = _coils(facts)
    field = qty(facts.positive("MagneticFieldStrength"), "T")
    magnet = [MagnetInput(id="magnet", nominal=MagnetNominalInput(field_strength=field))] if field else []
    if sends == hears:
        both = CoilNominalInput(transmits=True, receives=True)
        coils = [CoilInput(id=sends, label=sending, nominal=both)]
    else:
        coils = [
            CoilInput(id=sends, label=sending, nominal=CoilNominalInput(transmits=True)),
            CoilInput(id=hears, label=hearing, nominal=CoilNominalInput(receives=True)),
        ]
    return RecordedWithInput(
        elements=(
            _console(facts),
            *magnet,
            GradientInput(id="gradients"),
            *coils,
            StageInput(id="table", holds=("sample",)),
            SampleInput(id="sample"),
        ),
        edges=(
            *(FieldEdgeInput(source=one.id, target="sample") for one in magnet),
            FieldEdgeInput(source="gradients", target="sample"),
            RadioEdgeInput(source=sends, target="sample"),
            RadioEdgeInput(source="sample", target=hears),
        ),
    )


# ---- MR ----

#: DICOM's codes in SequenceVariant and ScanOptions.
CODES = {"MTC": HoldRole.MAGNETIZATION_TRANSFER, "FS": HoldRole.FAT_SUPPRESSION}
#: Those of ScanOptions, which older sidecars join by an underscore; so do names of GE's own.
OPTIONS = {"PER", "RG", "CG", "PPG", "FC", "PFF", "PFP", "SP", "FS"}

FAMILIES = {
    "SE": "SPIN_ECHO",
    "IR": "INVERSION_RECOVERY",
    "GR": "GRADIENT_RECALLED",
    "EP": "ECHO_PLANAR",
    "RM": "RESEARCH",
}
#: What the scanner did to the image after it was calculated, by the codes of ImageType.
CORRECTIONS = {
    "DIS2D": "distortion, in the plane",
    "DIS3D": "distortion, in the volume",
    "NORM": "receive sensitivity",
    "MOCO": "motion",
    "FIL": "filter",
}


def _codes(facts: Facts, key: str) -> list[str]:
    codes = facts.codes(key)
    if len(codes) == 1 and "_" in codes[0]:
        parts = codes[0].split("_")
        if key != "ScanOptions" or OPTIONS.issuperset(parts):
            return parts
    return codes


def _families(facts: Facts) -> list[str]:
    return [FAMILIES[code] for code in _codes(facts, "ScanningSequence") if code in FAMILIES]


def _is_3d(facts: Facts) -> bool | None:
    """Whether a slab was excited. None: nobody said, nor anything only slices have."""
    kind = facts.text("MRAcquisitionType")
    if kind in ("2D", "3D"):
        return kind == "3D"
    by_slice = facts.slice_order or facts.said.get("SliceTiming") or facts.count("MultibandAccelerationFactor")
    return False if by_slice else None


def _offsets(sizes: Mapping[str, int], facts: Facts, axis: str) -> np.ndarray | None:
    """When each slice was read, from the start of its volume."""
    times = facts.numbers("SliceTiming")
    if times is None:
        return None if facts.slice_times is None else np.asarray(facts.slice_times)
    if len(times) != sizes[axis]:
        logger.warning("%s slice times for %s slices: left out", len(times), sizes[axis])
        return None
    if len(times) > 1 and not np.ptp(times):
        return None  # a time nobody wrote down
    against = str(facts.said.get("SliceEncodingDirection", "")).endswith("-")
    return np.asarray(times[::-1] if against else times)


def _mr(sizes: Mapping[str, int], facts: Facts, kinds: Mapping[str, str]) -> Block | ReconstructionInput:
    volumes = sizes.get("t", 1)
    tr = facts.positive("RepetitionTime")
    slab = _is_3d(facts)
    # BIDS counts the slices along k where nobody says otherwise.
    across = facts.axis("SliceEncodingDirection") or "z"
    offsets = _offsets(sizes, facts, across) if slab is False else None
    axes, gives = _k_space(facts, slab, across)
    averages = facts.positive("NumberOfAverages")

    do: Any = _train(facts, gives, kinds, offsets, slab)
    # Slices excited within one repetition took turns in it; those that took longer each had their own.
    own_turn = False
    if slab is False and sizes[across] > 1:
        own_turn = offsets is not None and tr is not None and float(offsets.max()) >= tr
        if not own_turn:
            do = _slices(facts, offsets, across, do, IN_TURN)
    # A volume per repetition, as in echo-planar series: then the volumes are the repetitions.
    several = averages is not None and averages >= 2
    by_slice = offsets is not None or facts.slice_order is not None
    single_shot = slab is False and not own_turn and (by_slice or "ECHO_PLANAR" in _families(facts))
    paced = volumes > 1 and single_shot and not several and tr is not None
    if not paced:
        # How the lines were shared out over the repetitions is not said.
        do = repeated("repetition", None, do, IN_TURN, every=_time(facts, "RepetitionTime"))
    if own_turn:
        do = _slices(facts, offsets, across, do, None)
    if several and averages.is_integer():
        do = repeated("average", averages, do, combined=MEAN)

    # Siemens' "SENSE" also stands in sidecars of scans that skipped no line.
    skipped = max(facts.number(f"ParallelReductionFactor{way}Plane") or 1 for way in ("In", "OutOf")) > 1
    method = (facts.text("ParallelAcquisitionTechnique") or facts.text("MatrixCoilMode")) if skipped else None
    do = ReconstructionInput(
        axes=axes,
        method=None if method in ("None", "NONE", "OTHER") else method,
        corrections=_corrections(facts),
        do=tuple(do) if isinstance(do, tuple) else (do,),
        how=IN_TURN if isinstance(do, tuple) and len(do) > 1 else None,
    )
    if volumes > 1:
        do = _volumes(facts, volumes, do, tr if paced else facts.step if tr is None else None)
    return around(_throughout(facts, averages), kinds, do)


def _volumes(facts: Facts, volumes: int, do: Any, step: float | None) -> Block:
    """One volume after the other. Not every repetition time is the step between them: that of a
    slab is a line's."""
    starts = facts.numbers("VolumeTiming")
    if starts is not None and len(starts) == volumes <= MAX_LISTED:
        return over(["t"], do, starts=listed(np.asarray(starts), ["t"]))
    return over(["t"], do, every=constant(seconds(step)))


def _slices(facts: Facts, offsets: np.ndarray | None, axis: str, do: Any, how: Any) -> Block:
    if offsets is not None:
        return over([axis], do, how, starts=listed(offsets, [axis]))
    # Slices are rarely gone through as they lie: without their times, nobody said how.
    in_order = facts.slice_order == "sequential increasing"
    return over([axis], do, how, ordered=None if in_order else False)


def _corrections(facts: Facts) -> tuple[str, ...] | None:
    found = [CORRECTIONS[code] for code in facts.codes("ImageType") if code in CORRECTIONS]
    if facts.said.get("NonlinearGradientCorrection") is True and not any("distortion" in one for one in found):
        found.append("distortion")
    return tuple(dict.fromkeys(found)) or None


def _throughout(facts: Facts, averages: float | None) -> Set:
    options = _codes(facts, "ScanOptions")
    partial = facts.text("PartialFourierEnabled") == "YES" or "PFP" in options or "PFF" in options
    partial = partial or 0 < (facts.number("PartialFourier") or 1) < 1
    nucleus = (facts.text("ImagedNucleus") or facts.text("ResonantNucleus") or "").upper()
    letters, digits = "".join(filter(str.isalpha, nucleus)), "".join(filter(str.isdigit, nucleus))
    known = MrNucleus.__members__.get(f"{letters}{digits}")
    (sends, _), (hears, _) = _coils(facts)
    out: Set = {
        "scanner": _held(
            {
                "imaging_frequency": qty(facts.positive("ImagingFrequency"), "MHz"),
                "nucleus": word(known.value if known else None),
            },
            {
                "echo_train_length": facts.count("EchoTrainLength"),
                "partial_fourier": True if partial else None,
                "averages": averages if averages is not None and not averages.is_integer() else None,
                "delay_time": seconds(facts.positive("DelayTime")),
            },
        ),
        "table": _held({"patient_position": word(facts.text("PatientPosition"))}),
    }
    if sends != hears and (volts := facts.positive("TxRefAmp")):  # Siemens' reference amplitude
        out[sends] = _held({"reference_voltage": qty(volts, "V")})
    return out


def _factor(value: float | None) -> float | None:
    return value if value is not None and value >= 1 else None


def _k_space(facts: Facts, slab: bool | None, across: str) -> tuple[tuple[RawAxisInput, ...], tuple[str, ...]]:
    """What was read, and in which order one echo gives it: its frequencies last."""
    fraction = facts.number("PartialFourier")
    fraction = fraction if fraction is not None and 0 < fraction <= 1 else None
    way = facts.text("PartialFourierDirection")
    axes = []
    if slab:
        axes.append(
            RawAxisInput(
                name=f"k{across}",
                becomes=(across,),
                by=FOURIER,
                size=facts.count("PhaseEncodingStepsOutOfPlane"),
                acceleration=_factor(facts.number("ParallelReductionFactorOutOfPlane")),
                fraction=fraction if way == "SLICE_SELECT" else None,
            )
        )
    plane = [axis for axis in "zyx" if axis != across]
    phase = facts.axis("PhaseEncodingDirection") or facts.axis("PhaseEncodingAxis")
    if phase not in plane:
        # Lines, spokes or spirals: nobody said.
        axes.append(RawAxisInput(name="k", becomes=tuple(plane), by=FOURIER))
        return tuple(axes), tuple(axis.name for axis in axes)
    [frequency] = [axis for axis in plane if axis != phase]
    factor = _factor(facts.number("ParallelReductionFactorInPlane"))
    extra = facts.positive("PhaseOversampling")
    direction = facts.text("PhaseEncodingDirection")
    worked_out = "PhaseEncodingDirection" in facts.why  # then it is a claim, which can say so
    axes += [
        RawAxisInput(
            name=f"k{phase}",
            becomes=(phase,),
            by=FOURIER,
            size=_lines(facts, slab, factor, fraction),
            acceleration=factor,
            reference_lines=facts.count("RefLinesPE") if factor and factor > 1 else None,
            oversampling=1 + extra if extra else None,
            fraction=fraction if way in (None, "PHASE") else None,
            reversed=None if direction is None or worked_out else direction.endswith("-"),
        ),
        RawAxisInput(
            name=f"k{frequency}",
            becomes=(frequency,),
            by=FOURIER,
            size=facts.count("FrequencyEncodingSteps", "BaseResolution"),
        ),
    ]
    return tuple(axes), tuple(axis.name for axis in axes)


def _lines(facts: Facts, slab: bool | None, factor: float | None, fraction: float | None) -> int | None:
    """How many lines were really read. The steps can be those of a full scan, but an echo-planar
    shot is all that were."""
    train = facts.count("EchoTrainLength")
    whole = factor in (None, 1) and fraction in (None, 1)
    if not whole and slab is False and "ECHO_PLANAR" in _families(facts) and train and train > 1:
        return train
    return facts.count("PhaseEncodingSteps") if factor in (None, 1) else None


def _train(
    facts: Facts,
    gives: tuple[str, ...],
    kinds: Mapping[str, str],
    offsets: np.ndarray | None,
    slab: bool | None,
) -> tuple[Any, ...]:
    """One repetition: preparations, the excitation all times count from, echoes, spoiling."""
    (sends, _), (hears, _) = _coils(facts)

    def hold(role: HoldRole, *parts: str, **more: Any) -> HoldInput:
        held = settings({part: {} for part in parts}, kinds, bare=("COIL", "GRADIENT"))
        return HoldInput(role=role, settings=held, **more)

    steps: list[Any] = []
    inversion = facts.positive("InversionTime")
    if inversion or "INVERSION_RECOVERY" in _families(facts):
        at = constant(qty(-inversion, "s")) if inversion else None
        steps.append(hold(HoldRole.INVERSION, sends, at=at))
    options = _codes(facts, "ScanOptions")
    roles = [role for code, role in CODES.items() if code in [*_codes(facts, "SequenceVariant"), *options]]
    if facts.said.get("MTState") is True:
        roles.append(HoldRole.MAGNETIZATION_TRANSFER)
    if "SP" in options:  # in SequenceVariant the same letters are "spoiled"
        roles.append(HoldRole.SPATIAL_SATURATION)
    if roles:
        steps.append(grouped([hold(role, sends) for role in dict.fromkeys(roles)], UNKNOWN))

    thick = qty(facts.positive("SliceThickness"), "mm")
    varies = facts.said.get("VariableFlipAngleFlag")
    tipped = (
        *_claim(ClaimKind.FLIP_ANGLE, constant(qty(facts.number("FlipAngle"), "deg")), part=sends),
        # A slab's slice thickness is a partition's.
        *_claim(ClaimKind.SLICE_THICKNESS, constant(thick) if slab is False else None, part=sends),
        *_claim(ClaimKind.MULTIBAND_FACTOR, constant(_multiband(facts, offsets)), part=sends),
        *_claim(
            ClaimKind.OTHER,
            constant(varies) if isinstance(varies, bool) else None,
            part=sends,
            name="variable flip angle",
        ),
    )
    steps.append(hold(HoldRole.EXCITATION, sends, at=constant("0 s"), stated=tipped or None))
    steps += _echoes(facts, gives, kinds, hears)
    spoiling = facts.text("SpoilingType")
    if spoiled := {"RF": [sends], "GRADIENT": ["gradients"], "COMBINED": [sends, "gradients"]}.get(spoiling or ""):
        steps.append(hold(HoldRole.SPOILING, *spoiled))
    return tuple(steps)


def _multiband(facts: Facts, offsets: np.ndarray | None) -> int | None:
    """How many slices were excited at once, by their times where nobody says. None: not known."""
    if (stated := facts.count("MultibandAccelerationFactor")) is not None:
        return stated
    if offsets is None:
        return None
    _, counts = np.unique(np.round(offsets, 4), return_counts=True)
    return int(counts[0]) if len(set(counts)) == 1 else None


def _echoes(facts: Facts, gives: tuple[str, ...], kinds: Mapping[str, str], hears: str) -> list[ReadInput]:
    """A NIfTI file holds one echo, but a phase difference is of two."""
    elements = facts.text("ReceiveCoilActiveElements")
    if elements is None and _is_siemens(facts):
        listing = facts.text("CoilString") or ""
        elements = listing.split(":", 1)[1] if listing.lower().startswith("t:") else None
    held = settings({hears: _held({"elements": word(elements)})}, kinds, bare=())
    came_to = [
        *_claim(ClaimKind.PIXEL_BANDWIDTH, constant(qty(facts.positive("PixelBandwidth"), "Hz")), part=hears),
        *_claim(ClaimKind.OTHER, _time(facts, "EffectiveEchoSpacing"), part=hears, name="effective echo spacing"),
        *_claim(ClaimKind.OTHER, _time(facts, "TotalReadoutTime"), part=hears, name="total readout time"),
    ]
    pair = [_time(facts, key) for key in ("EchoTime1", "EchoTime2")]
    times = pair if all(pair) else [_time(facts, "EchoTime")]
    return [
        ReadInput(part=hears, gives=gives, at=at, settings=held or None, stated=tuple(came_to) or None)
        for at in times
    ]


def _mr_claims(facts: Facts) -> tuple[ClaimInput, ...] | None:
    """What the scanner says of the whole: what it calls the sequence, and what it did to who was in it."""
    sequence = {
        None: facts.text("PulseSequenceName") or facts.text("SequenceName"),
        "family": ", ".join(_families(facts)) or None,
        "type": facts.text("PulseSequenceType"),
        "program": facts.said.get("PulseSequenceDetails"),
        "protocol": facts.said.get("ProtocolName"),
        "variant": ", ".join(_codes(facts, "SequenceVariant")) or None,
        "options": ", ".join(_codes(facts, "ScanOptions")) or None,
    }
    way = facts.why.get("PhaseEncodingDirection")
    direction = way and ConstantValueInput(
        text=facts.text("PhaseEncodingDirection"), known_by=KnownBy.INFERRED, reason=way
    )
    return (
        *(claim for of, said in sequence.items() for claim in _claim(ClaimKind.SEQUENCE, word(said), of=of)),
        *_claim(
            ClaimKind.SLICE_THICKNESS,
            None if _is_3d(facts) is False else constant(qty(facts.positive("SliceThickness"), "mm")),
        ),
        *_claim(ClaimKind.FLOW_COMPENSATED, constant(True if "FC" in _codes(facts, "ScanOptions") else None)),
        *_claim(ClaimKind.SAR, constant(qty(facts.positive("SAR"), "W/kg"))),
        *_other("slice order", word(None if facts.said.get("SliceTiming") or facts.slice_times else facts.slice_order)),
        *_other("phase encoding direction", direction),
        *_other("arterial spin labelling", word(facts.text("ArterialSpinLabelingType"))),
        *_other("labelling duration", _time(facts, "LabelingDuration")),
        *_other("post-labelling delay", _time(facts, "PostLabelingDelay")),
        *_other("diffusion scheme", word(facts.text("DiffusionScheme"))),
        *_other("acquisition duration", _time(facts, "AcquisitionDuration")),
    ) or None


def _other(name: str, value: Value) -> list[ClaimInput]:
    return _claim(ClaimKind.OTHER, value or None, name=name)


# ---- CT ----


def _ct_scanner(facts: Facts) -> RecordedWithInput:
    beam = ("tube", "sample", "detector")
    return RecordedWithInput(
        elements=(
            _console(facts),
            XrayTubeInput(id="tube"),
            GantryInput(id="gantry", holds=("tube", "detector")),
            StageInput(id="table", holds=("sample",)),
            SampleInput(id="sample"),
            DetectorInput(id="detector"),
        ),
        edges=tuple(XrayEdgeInput(source=one, target=other) for one, other in pairwise(beam)),
    )


def _ct_mode(facts: Facts) -> str | None:
    """How the table moved, by the scanner's own word for it."""
    options = " ".join(facts.codes("ScanOptions")).upper()
    if "LOCALIZER" in facts.codes("ImageType"):
        return "CONSTANT_ANGLE"
    if "HELI" in options or "SPIRAL" in options:
        return "SPIRAL"
    return "SEQUENCED" if "AXIAL" in options else None


def _ct(sizes: Mapping[str, int], facts: Facts, kinds: Mapping[str, str]) -> Block | ReconstructionInput:
    mode = _ct_mode(facts)
    exposed = _time(facts, "ExposureTime")

    def read(*gives: str) -> ReadInput:
        return ReadInput(part="detector", gives=gives, duration=exposed)

    do: Any
    if mode == "CONSTANT_ANGLE":
        do = read("y", "x")
    else:
        spiral = mode == "SPIRAL"
        axes = [
            RawAxisInput(name="projection", becomes=("z", "y", "x") if spiral else ("y", "x"), by=PROJECTION),
            *([RawAxisInput(name="row", becomes=("z",), by=PROJECTION)] if spiral else []),
            RawAxisInput(name="column", becomes=("y", "x"), by=PROJECTION),
        ]
        do = ReconstructionInput(
            axes=tuple(axes),
            kernel=facts.text("ConvolutionKernel"),
            do=(read(*(axis.name for axis in axes)),),
        )
    if mode in ("SEQUENCED", "CONSTANT_ANGLE") and sizes["z"] > 1:
        do = over(["z"], do, ordered=False)
    if sizes.get("t", 1) > 1:
        do = _volumes(facts, sizes["t"], do, facts.step)
    held: Set = {
        "tube": _held(
            {
                "voltage": qty(facts.positive("XRayTubeVoltage") or facts.positive("KVP"), "kV"),
                "current": qty(facts.positive("XRayTubeCurrent"), "mA"),
            }
        ),
        "gantry": _held({"tilt": qty(facts.number("GantryDetectorTilt"), "deg")}),
        "table": _held({"patient_position": word(facts.text("PatientPosition"))}),
    }
    return around(held, kinds, do)


def _ct_claims(facts: Facts) -> tuple[ClaimInput, ...] | None:
    mode = _ct_mode(facts)
    return (
        *_claim(ClaimKind.ACQUISITION_MODE, word(mode)),
        *_claim(ClaimKind.TUBE_CHARGE, constant(qty(facts.positive("XRayExposure"), "mA*s")), part="tube"),
        *_claim(ClaimKind.PITCH, constant(facts.positive("SpiralPitchFactor")), part="table"),
        *_claim(ClaimKind.CT_DOSE_INDEX, constant(qty(facts.positive("CTDIvol"), "mGy"))),
        *_claim(ClaimKind.SLICE_THICKNESS, constant(qty(facts.positive("SliceThickness"), "mm"))),
        *_other("protocol", word(facts.said.get("ProtocolName"))),
    ) or None


# ---- What the values are ----

QUANTITIES = {
    "MAGNITUDE": ValueQuantity.MAGNITUDE,
    "PHASE": ValueQuantity.PHASE,
    "REAL": ValueQuantity.REAL,
    "IMAGINARY": ValueQuantity.IMAGINARY,
    "FIELDMAPHZ": ValueQuantity.FIELD_MAP,
}


#: What each is measured in: a unit of the dimension of one of these. The server refuses another.
MEASURED_IN = {ValueQuantity.PHASE: ("rad",), ValueQuantity.FIELD_MAP: ("Hz", "T")}


def unit_of(quantity: ValueQuantity, said: object) -> str | None:
    """The unit a header names, where it is one, and one of this quantity: "arbitrary" is none."""
    if not isinstance(said, str):
        return None
    try:
        unit = parse_unit(said)
        dimension = parse_dimension(unit)
    except ValueError:
        return None
    units = MEASURED_IN.get(quantity)
    fits = units is None or is_arbitrary_unit(unit) or dimension in {parse_dimension(one) for one in units}
    return unit if fits else None


def meaning(facts: Facts, modality: str) -> ValueMeaningInput | None:
    """What the numbers are, by what dcm2niix adds to the image type. The unit only where it is said."""
    codes = facts.codes("ImageType")
    kind = modality_of(facts, modality)
    if kind == "ct" and "Modality" in facts.said:
        # dcm2niix keeps the rescale, which is into Hounsfield units, but for a planning view.
        planned = "LOCALIZER" in codes
        return None if planned else ValueMeaningInput(quantity=ValueQuantity.ATTENUATION, unit="HU")
    found = {QUANTITIES[code] for code in codes if code in QUANTITIES}
    if kind != "mr" or len(found) != 1:
        return None
    quantity = found.pop()
    return ValueMeaningInput(quantity=quantity, unit=unit_of(quantity, facts.said.get("Units")))
