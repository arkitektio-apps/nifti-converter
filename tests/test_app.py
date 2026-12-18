"""Offline checks for what would go wrong silently: a transposed affine or axis order, and
scaled values truncated to the on-disk dtype."""

import nibabel as nib
import numpy as np

import app as M


def test_the_app_declares_its_action():
    declaration = M.app.registry.to_implement_agent_input().model_dump(
        mode="json", exclude_none=True
    )
    [implementation] = declaration["implementations"]
    assert implementation["interface"] == "convert_nifti_file_to_dataset"
    args = {arg["key"]: arg for arg in implementation["definition"]["args"]}
    assert args["file"]["identifier"] == "@mikro/file"
    assert "mikro" not in args and "task" not in args


def test_world_affine_matches_nibabel_on_an_oblique_affine():
    # A diagonal affine passes for its own transpose; this one does not.
    rotation = nib.eulerangles.euler2mat(z=0.3, y=-0.2, x=0.15)
    affine = nib.affines.from_matvec(rotation @ np.diag([0.9, 0.9, 3.0]), [12.0, -30.5, 7.25])
    matrix = np.asarray(M.world_affine(affine))

    voxels = np.array([[0.0, 0.0, 0.0], [17.0, 3.0, 41.0], [255.0, 128.0, 64.0]])  # (i, j, k)
    expected = nib.affines.apply_affine(affine, voxels)[:, ::-1]  # (S, A, R)
    got = (matrix[:, :3] @ voxels[:, ::-1].T).T + matrix[:, 3]  # from (z, y, x)
    assert np.allclose(got, expected)


def test_a_scaled_4d_volume_loads_slowest_first_as_float32(tmp_path):
    raw = (np.random.default_rng(0).random((6, 5, 4, 3)) * 30000).astype(np.int16)
    img = nib.Nifti1Image(raw, np.diag([3.0, 3.0, 3.0, 1.0]))
    img.header.set_slope_inter(0.5, 10.0)
    img.to_filename(tmp_path / "bold.nii")

    volume = M.load_volume(nib.load(tmp_path / "bold.nii"))

    assert volume.data.dims == ("t", "c", "z", "y", "x")
    assert volume.data.dtype == np.float32
    # voxel (i=1, j=2, k=3) at t=2 is (z=3, y=2, x=1), and is scaled, not truncated
    value = float(volume.data.isel(t=2, c=0, z=3, y=2, x=1))
    assert value == np.float32(raw[1, 2, 3, 2] * 0.5 + 10.0)
