# nifti-converter

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Farkitektio-apps%252Fnifti-converter)
<!-- /arkitekt:badge -->

Converts NIfTI volumes (`.nii`, `.nii.gz`, NIfTI-1 and -2) into pyramided mikro datasets.

## The action

**Convert NIfTI file to Dataset** (`convert_nifti_file_to_dataset`) takes a mikro `File`,
plus `levels`, `method` (pyramid reduction, `mean` by default), `stage_scene`,
`projection` (`mip`, `attenuated_mip`, `volume`, `isosurface`) and `world_name`.

- The voxel grid is uploaded as stored, never reoriented. Axes are `(t, c, z, y, x)`, with
  nibabel's `i` as `x`. Scaled data (`scl_slope`/`scl_inter`) is uploaded as float32.
- With an sform/qform, the volume is placed into that space (`scanner anat`, `MNI152`, ...)
  by the full affine, oblique included. MNI152 and Talairach are shared spaces. Without
  one, it is placed by voxel size alone.
- The whole header and its extensions are kept as JSON (`acquisitionMetadata`). TR, TE, the
  phase and slice encoding axes and the multiband factor are recorded as MR scanner state
  (`mr`); slice timing, `descrip` key=values, the encoding and the orientation as its devices.
  NIfTI names no modality: `modality="ct"` records the devices as CT state instead, `"none"`
  keeps the header only.
- There is one layer per channel. Statistical intents use a heat ramp, and the file's own
  `cal_min`/`cal_max` is used as the window when it is set.

## Developing

```sh
uv run pytest             # offline: no server
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
