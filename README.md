# nifti-converter

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Farkitektio-apps%252Fnifti-converter)
<!-- /arkitekt:badge -->

Converts NIfTI volumes (`.nii`, `.nii.gz`, NIfTI-1 and -2) into pyramided mikro datasets.

## The action

**Convert NIfTI file to Dataset** (`convert_nifti_file_to_dataset`) takes a mikro `File`,
plus `levels`, `method` (pyramid reduction, `mean` by default), `stage_scene`,
`projection` (`mip`, `attenuated_mip`, `volume`, `isosurface`), `world_name`, `modality` and `sidecar`.

- The voxel grid is uploaded as stored, never reoriented. Axes are `(t, c, z, y, x)`, with
  nibabel's `i` as `x`. Scaled data (`scl_slope`/`scl_inter`) is uploaded as float32.
- With an sform/qform, the volume is placed into that space (`scanner anat`, `MNI152`, ...)
  by the full affine, oblique included. MNI152 and Talairach are shared spaces. Without
  one, it is placed by voxel size alone.
- The whole header and its extensions are kept as JSON with the NIfTI file, and the sidecar's JSON with
  the sidecar (`setFileMetadata`). The dataset names both as its source files.
- There is one layer per channel. Statistical intents use a heat ramp, and the file's own
  `cal_min`/`cal_max` is used as the window when it is set.

## How it was recorded

A NIfTI header holds little of the scan. The BIDS `.json` that dcm2niix writes beside it holds most,
so give it as `sidecar`: it wins over the header. `facts.py` reads both, `scan_recording.py` says it.

| | in the header | in the sidecar |
|---|---|---|
| scanner, field, coils, gradients | field (SPM) | maker, model, serial number, field, coils |
| repetition and echo time | dcm2niix (echo time to two digits), dicm2nii, SPM | exact |
| flip angle | SPM | yes |
| slices | their order (`slice_code`), rarely their times | their times |
| phase encoding | the axis (`dim_info`); its direction from `phase=` | axis and direction |
| lines, acceleration, partial Fourier, preparations, bandwidth, SAR | | yes |
| CT: tube, exposure, kernel, helical or axial | | yes |

- **MR** is said as volumes, averages, repetitions, slices and one repetition's pulses and echoes,
  inside the reconstruction that made the image of them; **CT** as volumes and slices of projections.
- What was worked out is marked as inferred, with the reason. What nobody said is left open: the way
  the slices were gone through, whether slices or a slab were excited, which lines were read.
- A file that says nothing of a scan (a template, a CT without its sidecar) gets no recording, and a
  calculated map (statistics, vectors, RGB) gets the scanner but no recording.
- NIfTI names no modality. `modality` says it (`mr` unless told otherwise), the sidecar's `Modality`
  wins, and `none` records nothing.

Not said:

- When the scan began, unless the sidecar's `AcquisitionDateTime` names its time zone.
- `slice_code` of multiband scans: dcm2niix guesses it there, and wrongly.
- b-values and directions: they are in `.bval` and `.bvec` files, which the action does not take.
- What DICOM and AFNI extensions hold. They are kept, not read.
- A sidecar's CT values are those of the first slice, and dcm2niix leaves out the tube voltage.

## Developing

```sh
uv run pytest             # offline: no server
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
