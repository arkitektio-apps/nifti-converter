"""What a NIfTI file and the JSON beside it say of a scan, in one vocabulary.

A sidecar has names and units for it (BIDS: seconds, tesla, megahertz, degrees), so what the
header says is put into the same words. The header itself has little: the axes that were phase-
and frequency-encoded (``dim_info``), the step from one volume to the next (``pixdim[4]``), the
order of the slices (``slice_code``), and 80 characters that each program fills its own way:

    dcm2niix    TE=30;Time=134935.305;phase=1;mb=2        TE in ms to two digits, once with dwell=
    dicm2nii    phase=-y;readout=0.03;dwell=0.5;TE=30;time=20240501...
    SPM         3T 2D EP TR=3000ms/TE=30ms/FA=90deg 01-May-2024 13:49:35.3

The sidecar wins over the header. A sidecar kept in a header extension counts as one.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import nibabel as nib

from recorded import text

logger = logging.getLogger(__name__)

TEMPORAL_UNITS = {"sec": 1.0, "msec": 1e-3, "usec": 1e-6}

#: No two volumes lie further apart than this. Older FSL files count milliseconds and say seconds.
LONGEST_STEP = 600.0

#: The voxel axes i, j, k are x, y, z here.
AXES = {"i": "x", "j": "y", "k": "z"}

DCM2NIIX = re.compile(r"(?:TE=[^;]*;)?Time=[\d.]+(?:;(?:phase=[01]|dwell=[\d.]+|mb=\d+))*$")
SPM = re.compile(
    r"(?P<field>[\d.]+)T (?P<kind>2D|3D) (?P<sequence>\S+) "
    r"TR=(?P<tr>[\d.]+)ms/TE=(?P<te>[\d.]+)ms/FA=(?P<fa>[\d.]+)deg(?:/SO=(?P<options>\S+))?"
)


@dataclass
class Facts:
    """BIDS keys and what was said of them, with why of those that were worked out."""

    said: dict[str, Any] = field(default_factory=dict)
    why: dict[str, str] = field(default_factory=dict)
    #: Whether a sidecar said anything.
    sidecar: bool = False
    #: Seconds from one volume to the next, as NIfTI defines it.
    step: float | None = None
    #: NIfTI's name for the order of the slices.
    slice_order: str | None = None
    #: When each slice was read by that, along the voxel axis, in seconds.
    slice_times: list[float] | None = None

    def number(self, key: str) -> float | None:
        return number(self.said.get(key))

    def positive(self, key: str) -> float | None:
        """A number that some scanners write as 0 when they did not work it out."""
        value = self.number(key)
        return value if value is not None and value > 0 else None

    def count(self, *keys: str) -> int | None:
        """The first of these that says how many: 0 says that nobody counted."""
        found = (self.number(key) for key in keys)
        return next((int(value) for value in found if value and value >= 1), None)

    def numbers(self, key: str) -> list[float] | None:
        value = self.said.get(key)
        if not isinstance(value, (list, tuple)):
            return None
        found = [number(one) for one in value]
        return None if not found or None in found else found

    def text(self, key: str) -> str | None:
        return ", ".join(self.codes(key)) or None

    def codes(self, key: str) -> list[str]:
        r"""A value of one or several words: a list, or ``SK\SP`` as DICOM joins them."""
        value = self.said.get(key)
        if value is None or isinstance(value, (bool, dict)):
            return []
        parts = value if isinstance(value, (list, tuple)) else str(value).split("\\")
        return [one for part in parts if (one := text(part)) is not None]

    def axis(self, key: str) -> str | None:
        return AXES.get(str(self.said.get(key) or "")[:1])


def number(value: Any) -> float | None:
    """A finite number, or None."""
    if value is None or isinstance(value, (bool, list, tuple, dict)):
        return None
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


def facts_of(img: Any, sidecar: Mapping[str, Any] | None = None) -> Facts:
    """Everything the header, its extensions and the sidecar say of the scan."""
    out = Facts()
    _header(img, out)
    beside = {**_embedded(img.header), **(sidecar or {})}
    beside = {key: value for key, value in beside.items() if value not in (None, "", [])}
    out.sidecar = bool(beside)
    out.said |= beside
    for key in beside:
        out.why.pop(key, None)
    if "PhaseEncodingAxis" in beside or "PhaseEncodingDirection" in beside:
        own = "PhaseEncodingDirection" if "PhaseEncodingDirection" in beside else "PhaseEncodingAxis"
        for key in {"PhaseEncodingDirection", "PhaseEncodingAxis"} - {own, *beside}:
            out.said.pop(key, None)
            out.why.pop(key, None)
    _slices(img, out)
    return out


def modality_of(facts: Facts, asked: str) -> str:
    """What scanned it: the sidecar's word, else what the caller took it for. "none" stays."""
    said = str(facts.said.get("Modality") or "").lower()
    if asked == "none" or not said:
        return asked
    if said != asked:
        logger.info("The sidecar says %s, not %s", said, asked)
    return said


def began(facts: Facts) -> datetime.datetime | None:
    """When the scan began, where that names its time zone: a time of a clock nobody knows the
    zone of stays in the metadata."""
    try:
        when = datetime.datetime.fromisoformat(str(facts.said.get("AcquisitionDateTime")))
    except ValueError:
        return None
    return when if when.tzinfo is not None else None


# ---- Extensions ----


def _embedded(header: Any) -> dict[str, Any]:
    """The scan's facts out of extensions that hold a JSON object of them."""
    found: dict[str, Any] = {}
    for extension in getattr(header, "extensions", None) or ():
        try:
            loaded = json.loads(extension.content.rstrip(b"\x00"))
        except ValueError:  # a comment, DICOM, AFNI's XML: it is kept in the metadata
            continue
        if isinstance(loaded, Mapping) and {"EchoTime", "RepetitionTime", "Modality"} & loaded.keys():
            found |= loaded
    return found


# ---- The header ----


def _header(img: Any, out: Facts) -> None:
    header = img.header
    descrip = text(header["descrip"]) or ""
    seconds = TEMPORAL_UNITS.get(header.get_xyzt_units()[1])
    volumes = img.shape[3] if len(img.shape) > 3 else 1
    step = number(header["pixdim"][4])
    if seconds is None or not step or step < 0:
        step = None
    elif (step := float(f"{step * seconds:.7g}")) > LONGEST_STEP:  # it is a float32
        logger.warning("%g s from one volume to the next cannot be: left out", step)
        step = None
    out.step = step if volumes > 1 else None

    from_dcm2niix = DCM2NIIX.match(descrip) is not None
    if from_dcm2niix and step and "TE=" in descrip:
        out.said["RepetitionTime"] = step  # it writes the TR there, for a single volume too
    if (spm := SPM.match(descrip)) is not None:
        out.said |= {
            "MagneticFieldStrength": float(spm["field"]),
            "MRAcquisitionType": spm["kind"],
            "ScanningSequence": spm["sequence"],
            "RepetitionTime": float(spm["tr"]) / 1000,
            "EchoTime": float(spm["te"]) / 1000,
            "FlipAngle": float(spm["fa"]),
        }
        if spm["options"] and spm["options"] != "no":
            out.said["ScanOptions"] = spm["options"]

    frequency, phase, slices = header.get_dim_info()
    named = {"PhaseEncodingAxis": phase, "FrequencyEncodingAxis": frequency, "SliceEncodingDirection": slices}
    out.said |= {key: "ijk"[axis] for key, axis in named.items() if axis is not None}

    count = img.shape[2] if len(img.shape) > 2 else 1
    pairs = dict(part.split("=", 1) for part in descrip.split(";") if "=" in part) if spm is None else {}
    _descrip({key.strip(): value.strip() for key, value in pairs.items()}, from_dcm2niix, phase, count, out)


def _descrip(said: dict[str, str], from_dcm2niix: bool, phase: int | None, slices: int, out: Facts) -> None:
    """The pairs of dcm2niix and dicm2nii. Those of anybody else are only kept."""
    if not from_dcm2niix and "time" not in said:
        return
    if (echo := number(said.get("TE"))) is not None and echo > 0:
        out.said["EchoTime"] = float(f"{echo / 1000:.9g}")
        if from_dcm2niix:
            out.why["EchoTime"] = f"dcm2niix writes it to two digits into the header: {said['TE']} ms"
    if spacing := number(said.get("dwell")):
        out.said["EffectiveEchoSpacing"] = float(f"{spacing / 1000:.9g}")
    if readout := number(said.get("readout")):
        out.said["TotalReadoutTime"] = readout
    # dcm2niix counts the slices with the same time, which are all of them where it has no times: CT.
    if (at_once := number(said.get("mb"))) is not None and 1 <= at_once < slices and echo:
        out.said["MultibandAccelerationFactor"] = int(at_once)
    way = said.get("phase", "")
    if from_dcm2niix and way in ("0", "1") and phase in (0, 1):
        # 1 is along DICOM's rows and columns, and dcm2niix turned the columns over.
        against = (way == "1") == (phase == 1)
        out.said["PhaseEncodingDirection"] = "ij"[phase] + ("-" if against else "")
        out.why["PhaseEncodingDirection"] = (
            f"dcm2niix wrote phase={way} of the axis {'ij'[phase]} into the header, "
            "and turns the columns over unless it is told not to"
        )
    elif not from_dcm2niix and (match := re.fullmatch(r"(-?)([xyz])", way)) is not None:
        out.said["PhaseEncodingDirection"] = "ijk"["xyz".index(match[2])] + match[1]


def _slices(img: Any, out: Facts) -> None:
    header = img.header
    code = int(header["slice_code"])
    if not code:
        return
    order = nib.nifti1.slice_order_codes.label.get(code)
    if (out.count("MultibandAccelerationFactor") or 1) > 1:
        # It is a guess at the first few of them: slices excited together go another way.
        logger.info("Several slices were excited at once: their order is not %s", order)
        return
    out.slice_order = order
    try:
        times = header.get_slice_times()  # needs slice_duration and the slices' axis
    except nib.spatialimages.HeaderDataError:
        return
    unit = TEMPORAL_UNITS.get(header.get_xyzt_units()[1])
    if unit is not None and header["slice_duration"] > 0 and all(time is not None for time in times):
        out.slice_times = [round(float(time) * unit, 7) for time in times]
