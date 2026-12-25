"""What is said of how a volume was recorded, by files as dcm2niix, SPM and FSL write them."""

import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np

import app as M
from facts import facts_of
from scan_recording import meaning, recorded

SIZES = {"t": 3, "c": 1, "z": 4, "y": 8, "x": 8}
EPI = {
    "Modality": "MR",
    "MagneticFieldStrength": 3,
    "Manufacturer": "Siemens",
    "MRAcquisitionType": "2D",
    "ScanningSequence": "EP",
    "ImageType": ["ORIGINAL", "PRIMARY", "M", "ND", "MAGNITUDE"],
    "EchoTime": 0.0302,
    "RepetitionTime": 2,
    "FlipAngle": 71,
    "PhaseEncodingDirection": "j-",
    "MatrixCoilMode": "SENSE",
    "ParallelReductionFactorInPlane": 1,
    "SliceTiming": [0, 1, 0.5, 1.5],
}


def image(shape=(8, 8, 4, 3), descrip="", dim_info=(0, 1, 2), step=2.0, slice_code=0, extensions=()):
    img = nib.Nifti1Image(np.zeros(shape, np.int16), np.diag([3.0, 3.0, 3.0, 1.0]))
    header = img.header
    header.set_xyzt_units("mm", "sec")
    header.set_dim_info(*dim_info)
    header["descrip"] = descrip.encode()
    header["pixdim"][4] = step
    header["slice_code"] = slice_code
    header.extensions.extend(nib.nifti1.Nifti1Extension(code, raw) for code, raw in extensions)
    return img


def said(img, sidecar=None, sizes=SIZES, modality="mr", **more):
    how = recorded(sizes, facts_of(img, sidecar), modality, **more)
    dump = how.recording and how.recording.model_dump(mode="json", exclude_none=True)
    return how, list(steps(dump)) if dump else []


def steps(block):
    yield block
    for inner in block.get("do") or ():
        yield from steps(inner)


def loops(found):
    return [step for step in found if step["kind"] == "LOOP"]


def test_a_sidecar_says_a_series_volume_by_volume_and_slice_by_slice():
    how, found = said(image(descrip="TE=30;Time=120000.000;phase=1"), EPI)
    volumes, slices = loops(found)
    assert volumes["over"][0]["axis"] == "t" and volumes["every"]["quantity"] == "2 s"
    assert slices["over"][0]["axis"] == "z" and slices["starts"]["numbers"] == [0, 1, 0.5, 1.5]
    [image_] = [step for step in found if step["kind"] == "RECONSTRUCTION"]
    phase, frequency = image_["axes"]
    assert (phase["name"], phase["reversed"], frequency["name"]) == ("ky", True, "kx")
    assert "method" not in image_  # nothing was skipped: "SENSE" is only the setting's name
    [read] = [step for step in found if step["kind"] == "READ"]
    assert read["at"] == {"kind": "CONSTANT", "quantity": "30.2 ms"}  # not the header's two digits
    assert meaning(facts_of(image(), EPI), "mr").quantity.value == "MAGNITUDE"
    assert how.started_at is None


def test_the_header_of_dcm2niix_alone_says_what_it_can_and_how_sure():
    how, found = said(image(descrip="TE=30;Time=120000.000;phase=1", slice_code=3))
    volumes, slices = loops(found)
    assert volumes["every"]["quantity"] == "2 s"
    assert slices["ordered"] is False and "starts" not in slices  # an order, and no times
    [read] = [step for step in found if step["kind"] == "READ"]
    assert read["at"]["known_by"] == "INFERRED" and read["at"]["quantity"] == "30 ms"
    others = {claim.name: claim.value for claim in how.stated}
    assert others["slice order"].text == "alternating increasing"
    assert others["phase encoding direction"].text == "j-"
    assert others["phase encoding direction"].known_by == "INFERRED"


def test_an_order_of_slices_that_were_excited_together_is_not_believed():
    how, _ = said(image(descrip="TE=30;Time=120000.000;phase=1;mb=2", slice_code=1))
    assert "slice order" not in {claim.name for claim in how.stated}


def test_spm_wrote_the_sequence_into_the_header():
    descrip = "3T 3D GR TR=8ms/TE=4.6ms/FA=9deg 01-May-2024 13:49:35.3"
    how, found = said(image((8, 8, 4), descrip), sizes=SIZES | {"t": 1})
    [repetition] = loops(found)  # a slab: its slices were calculated
    assert repetition["every"]["quantity"] == "8 ms"
    [image_] = [step for step in found if step["kind"] == "RECONSTRUCTION"]
    assert [axis["name"] for axis in image_["axes"]] == ["kz", "ky", "kx"]
    [magnet] = [part for part in how.recorded_with.elements if part.kind == "MAGNET"]
    assert magnet.nominal.field_strength is not None


def test_nothing_is_said_of_a_template_a_ct_without_sidecar_or_when_told_so():
    none = (None, None, None)
    for img in (image((8, 8, 4), "FSL3.3", none), image((8, 8, 4), "Time=0.000;mb=4", none, slice_code=1)):
        assert said(img)[0].recorded_with is None
    assert said(image(), EPI, modality="none")[0].recorded_with is None


def test_a_calculated_map_was_not_read():
    how, found = said(image(), EPI, calculated=True)
    assert how.recorded_with is not None and not found


def test_milliseconds_that_say_they_are_seconds_are_left_out():
    assert facts_of(image(step=2000.0, dim_info=(None, None, None))).step is None


def test_a_ct_by_its_sidecar():
    ct = {"Modality": "CT", "ScanOptions": "HELICAL", "XRayTubeCurrent": 300, "ConvolutionKernel": "SOFT"}
    how, found = said(image((8, 8, 4)), ct, sizes=SIZES | {"t": 1})
    assert not loops(found)
    [image_] = [step for step in found if step["kind"] == "RECONSTRUCTION"]
    assert image_["kernel"] == "SOFT"
    assert how.stated[0].value.text == "SPIRAL"
    assert meaning(facts_of(image(), ct), "mr").unit == "HU"


def test_the_metadata_keeps_the_header_and_every_extension_whole():
    raw = b"\x08\x00\x05\x00CS\n\x00ISO_IR 100\xff\xfe"
    img = image(extensions=[("comment", b"by hand"), (0, raw)])
    kept = json.loads(M.header_json(SimpleNamespace(name="a.nii", id="1"), img, M.load_volume(img), None))
    assert set(kept["header"]) == set(img.header.keys())
    comment, binary = kept["extensions"]
    assert comment["content"] == "by hand"
    assert M.base64.b64decode(binary["base64"]) == raw


def test_each_file_keeps_what_it_says_itself():
    kept = []
    mikro = SimpleNamespace(set_file_metadata=lambda **said: kept.append(said))
    img = image()
    nifti, sidecar = SimpleNamespace(name="a.nii", id="1"), SimpleNamespace(name="a.json", id="2")
    args = (img, M.load_volume(img), SimpleNamespace(note=None))
    M.keep_records(mikro, nifti, *args, sidecar, EPI)
    assert [(said["file"], said["format"]) for said in kept] == [("1", "nifti"), ("2", "bids")]
    assert "sidecar" not in json.loads(kept[0]["metadata_string"])
    assert json.loads(kept[1]["metadata_string"]) == EPI
