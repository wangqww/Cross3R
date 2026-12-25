<div align="center">

# Cross3R

### Seeing Across Skies and Streets: Feedforward 3D Reconstruction from Satellite, Drone, and Ground Images

**NeurIPS 2026**

Qiwei Wang<sup>1*</sup>, Zhongyao Tuo<sup>1*</sup>, Xianghui Ze<sup>2</sup>, Yujiao Shi<sup>1&dagger;</sup>

<sup>1</sup>ShanghaiTech University &nbsp;&nbsp; <sup>2</sup>Nanjing University of Science and Technology<br>
<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2605.07978-b31b1b.svg)](https://arxiv.org/abs/2605.07978)
[![Project Page](https://img.shields.io/badge/Project-Page-1f72b8.svg)](https://wangqww.github.io/Cross3R-page/)
[![Weights](https://img.shields.io/badge/Weights-Google%20Drive-34a853.svg)](https://drive.google.com/drive/folders/1QapOXhgCCqWLeAYRIFuG4LuPj6MggIxz)
[![Venue](https://img.shields.io/badge/NeurIPS-2026-6c4ab6.svg)](https://arxiv.org/abs/2605.07978)

**One forward pass turns a satellite image, ground photos and drone photos of the same place into a single metric 3D scene with every camera placed on the map.**

</div>

## Overview

Cross3R is a feedforward network for cross-view 3D reconstruction. It takes **2 to 6 unposed images of one place**:

- a **satellite or aerial orthophoto** (top-down view),
- **ground-level photos** (ordinary pinhole cameras),
- **drone (UAV) photos** (pinhole cameras looking down and forward),

and predicts, in one shared coordinate frame:

- a **per-pixel 3D point map** for every view,
- the **camera pose** of every view,
- the **position and heading of each ground or UAV camera on the satellite map**,
- **metric scale** taken from the satellite view: give the metres per pixel of your satellite image (or the width of ground it covers) and the output is in metres.

No camera intrinsics, GPS or poses are needed as input. The satellite view is optional; without it the reconstruction has no metric scale and no map placement.

Videos and an interactive point-cloud viewer are on the [project page](https://wangqww.github.io/Cross3R-page/).

## Installation

Python 3.10 or newer and a CUDA GPU are recommended. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/wangqww/Cross3R.git
cd Cross3R
uv venv --python 3.10
source .venv/bin/activate
# install the PyTorch build that matches your CUDA version, see https://pytorch.org/get-started/locally/
uv pip install torch torchvision
uv pip install -r requirements.txt
```

With plain pip:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

The sky filter uses SegFormer-B5 (ADE20K) through `transformers`; its weights are downloaded from Hugging Face the first time it runs. Pass `--no-sky-filter` to skip it.

## Download the weights

The weights are on Google Drive: [Cross3R weights](https://drive.google.com/drive/folders/1QapOXhgCCqWLeAYRIFuG4LuPj6MggIxz).

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1QapOXhgCCqWLeAYRIFuG4LuPj6MggIxz" -O weights/cross3r
sha256sum weights/cross3r/cross3r.safetensors
# expected: 26a6f1f1ae646a42e4b13526b4a7918c089ea95eeb245d85e2aa031f0d42cbf6
```

The weights folder must look like this:

```
weights/cross3r/
├── cross3r.safetensors
└── config.json
```

## Quick start

### Command line

```bash
python infer.py --weights weights/cross3r \
    --sat examples/amsterdam_dam/satellite.jpg --sat-width-m 140 \
    --ground examples/amsterdam_dam/ground.jpg \
    --out outputs/amsterdam_dam
```

Full usage:

```
python infer.py --weights WEIGHTS_DIR [--sat SAT.jpg (--sat-m-per-px 0.3 | --sat-width-m 150)]
                [--ground G1.jpg ...] [--uav U1.jpg ...] --out OUT_DIR
                [--size 504] [--device cuda] [--no-sky-filter] [--max-points N]
```

| Argument | Meaning |
|---|---|
| `--weights` | folder with `cross3r.safetensors` and `config.json` |
| `--sat` | satellite or aerial orthophoto (optional; without it the output has no metric scale) |
| `--sat-m-per-px` | metres per pixel **of the image file you pass** (the original, before any cropping or resizing by the script) |
| `--sat-width-m` | alternatively, the width of ground the image covers, in metres |
| `--ground` | one or more ground-level photos |
| `--uav` | one or more drone photos |
| `--out` | output folder |
| `--size` | network input size in pixels (default 504, the trained size) |
| `--device` | torch device to run on (`cuda` in the usage line above) |
| `--no-sky-filter` | keep sky pixels in the point cloud |
| `--max-points` | keep at most N points in the exported point cloud |

`--sat` needs exactly one of `--sat-m-per-px` and `--sat-width-m` (a positive number); without `--sat` neither is accepted. Use 2 to 6 images in total. The satellite view is always placed first internally. Every image is first rotated by its EXIF orientation, then centre-cropped to a square and resized to `--size`; the script accounts for this crop and resize when it converts your metres per pixel to the network input.

### Python API

```python
from cross3r import Cross3R, load_view

model = Cross3R.from_pretrained("weights/cross3r", "cuda")
views = [
    load_view("examples/amsterdam_dam/satellite.jpg", "satellite"),
    load_view("examples/amsterdam_dam/ground.jpg", "ground"),
]
out = model.predict(views)
```

`kind` is one of `"satellite"`, `"ground"` or `"uav"`. `load_view` applies the EXIF orientation, the centre square crop and the resize to 504 px and returns the image tensor together with the crop and scale it used. The prediction holds the per-view point maps (`points` in the shared frame, `local_points` in each camera frame), the camera-to-world poses (`camera_poses`) and the predicted satellite scale `sat_mpp` (model units per satellite pixel). The model has no confidence output.

### Metric scale

The network predicts geometry in its own units together with `sat_mpp`. With the satellite's metres per pixel at the network input size,

```
metres per model unit = (satellite m/px at the network input) / sat_mpp
satellite m/px at the network input = (m/px of your image) * (side of the square crop in pixels) / 504
```

`infer.py` does this for you from `--sat-m-per-px` or `--sat-width-m` (the helpers are in `cross3r/scale.py`). No fixed satellite width is assumed: any crop inside the recommended range works, as long as you state its scale.

## Outputs

`infer.py` writes into `OUT_DIR`:

| File | Content |
|---|---|
| `points.ply` | coloured point cloud of all views (binary PLY: float32 xyz, uint8 rgb), in metres when the satellite scale is given. Sky (ground and UAV views only), depth-edge pixels and isolated flying points are removed; with a satellite view, so are points outside a square of 1.2 x the satellite input's ground width centred on it, or outside -30 to 200 m in height around the ground level. |
| `cameras.json` | one entry per view: `kind`, `file`, `c2w` (4x4 camera-to-world, metres). For ground and UAV views also the camera position on the satellite map, `x_m`, `y_m` (x to the right, y up in the satellite image), its pixel position `u`, `v` in the satellite input, `heading_deg` (clockwise from the satellite image's up direction; this is the compass heading when the satellite image is north-up) and `height_m` above the local ground. |
| `overview.png` | the numbered input views, the cameras drawn on the satellite image (when a satellite view is given) and the filtered point cloud seen from above |
| `pred.npz` | raw network outputs |

Filtering used for `points.ply`: a sky mask from SegFormer-B5 (ADE20K class "sky", dilated by 3 px, never applied to the satellite view), a depth-edge test (relative tolerance 0.03 over a 3x3 window) and statistical outlier removal (16 neighbours, 2 standard deviations). With a satellite view (metric output), the cloud is also cropped, before the outlier removal, to `|x|, |y| <= 0.6 x` the ground width of the satellite input (the centred square passed to the network), i.e. 1.2 x the satellite footprint around its centre, and to heights from -30 m to 200 m around the ground level (`CROP_FACTOR` and `Z_RANGE_M` in `infer.py`).

## Examples

`examples/` holds three input sets made from openly licensed photos and open government orthophotos. Each folder has an `example.json` with the satellite scale and an `ATTRIBUTION.md` with the image credits. All satellite crops are north-up, 1008 x 1008 px and cover 140 m (0.139 m/px).

| Folder | Place | Views | What to look for |
|---|---|---|---|
| [`amsterdam_dam`](examples/amsterdam_dam) | Dam Square, Amsterdam | satellite + ground | the camera should face west, towards the Royal Palace on the west side of the square |
| [`lucerne_chapel_bridge`](examples/lucerne_chapel_bridge) | Chapel Bridge, Lucerne | satellite + ground | the camera should face the Water Tower; the predicted position is less reliable than the heading |
| [`tokyo_shibuya`](examples/tokyo_shibuya) | Shibuya Crossing, Tokyo | satellite + ground | a dense city crossing with a large crowd in front of the camera |

```bash
python infer.py --weights weights/cross3r \
    --sat examples/amsterdam_dam/satellite.jpg --sat-width-m 140 \
    --ground examples/amsterdam_dam/ground.jpg --out outputs/amsterdam_dam

python infer.py --weights weights/cross3r \
    --sat examples/lucerne_chapel_bridge/satellite.jpg --sat-width-m 140 \
    --ground examples/lucerne_chapel_bridge/ground.jpg --out outputs/lucerne_chapel_bridge

python infer.py --weights weights/cross3r \
    --sat examples/tokyo_shibuya/satellite.jpg --sat-width-m 140 \
    --ground examples/tokyo_shibuya/ground.jpg --out outputs/tokyo_shibuya
```

`--sat-width-m 140` is equivalent to `--sat-m-per-px 0.1389` for these 1008 px crops.

## KITTI cross-view localisation

Zero-shot, with the released weights: Cross3R is never trained on KITTI. For each test pair of the KITTI cross-view
benchmark, the network gets the ground image and a satellite image turned by an unknown angle (up to ±180 degrees),
with the camera up to 20 m from the satellite centre; the predicted camera position and heading on the satellite image
are compared with the ground truth.

**Data.** Our prepared KITTI folder on Google Drive, released with [BevSplat](https://github.com/wangqww/BevSplat):
**[KITTI (Google Drive)](https://drive.google.com/drive/folders/1jYinXNmEzcUO3JBiAHtrlF9AUOtljc2v)**. It holds the official KITTI raw data (`raw_data/`) and the satellite images of
the benchmark (`satmap/`), as one archive in 164 parts (701.5 GB compressed, about 860 GB restored); download the
whole folder and restore it as [eval/kitti/README.md](eval/kitti/README.md#data) says. The split files
`test1_files.txt` and `test2_files.txt` are in the `dataLoader/` folder of
[HighlyAccurate](https://github.com/YujiaoShi/HighlyAccurate/tree/main/dataLoader) or
[BevSplat](https://github.com/wangqww/BevSplat/tree/main/dataLoader).

**Run** from the repository root, with the weights downloaded as above (`KITTI_ROOT` is the restored `KITTI` folder):

```bash
python eval/kitti/eval_kitti.py --weights weights/cross3r --kitti-root KITTI_ROOT \
    --split-file HighlyAccurate/dataLoader/test2_files.txt --out outputs/kitti_test2
```

**Results** of the released weights with this code (the default input form `pad81`, the official KITTI images):

| Split | Pairs | Position error mean / median (m) | Heading error mean / median (deg) | Lateral R@1 / 3 / 5 m (%) | Longitudinal R@1 / 3 / 5 m (%) | Orientation R@1 / 3 / 5 deg (%) |
|---|---|---|---|---|---|---|
| Test 2 (cross-area) | 7,542 | 4.22 / 2.48 | 4.40 / 1.67 | 59.89 / 93.48 / 97.28 | 24.87 / 65.66 / 80.97 | 32.23 / 74.42 / 90.45 |
| Test 1 (same-area) | 3,773 | 5.16 / 2.89 | 8.25 / 2.08 | 50.97 / 85.87 / 93.82 | 22.21 / 59.21 / 74.40 | 26.13 / 64.46 / 82.40 |

On Test 2 (cross-area), against published methods that are all trained on KITTI, Cross3R is best in all ten columns
of the comparison among the methods that, like it, start from an unknown heading (±180 degrees), and its mean and
median position errors (4.22 / 2.48 m) and its longitudinal recall at 5 m (80.97%) are also better than those of every
method that knows the heading up to ±10 degrees and reports them; in the other seven columns the best ±10 degree
method is ahead. Test 1 was used to choose the input form, so it is
not a blind test. Multi-GPU runs, figures, the metrics and the comparison
tables: [eval/kitti/README.md](eval/kitti/README.md).

## Recommended inputs

**Trained input ranges**

- Satellite / aerial view: a nadir orthophoto, square crop covering 70-210 m of ground, any rotation (north-up is not required), centre within about 20 m of the ground camera.
- Ground view: pinhole photos with a horizontal field of view of 25-100 deg, pitch -10 to +20 deg and roll within 5 deg.
- UAV view: down-looking pinhole views from 45-280 m above ground, horizontal field of view 20-100 deg.
- 2-6 views, satellite first, all views the same size; square inputs from 322 to 504 px.

**What to provide**

- **Satellite**: a nadir orthophoto (0.1-0.6 m/px source).
  - Crop a square covering 70-210 m of ground; anything in this range works, 140 m is a good default.
  - North-up is not required, but with a north-up image the predicted heading is a compass heading.
  - Note its metres per pixel (that of the image file you pass is enough; the script rescales it to the network input) or the ground width it covers. This sets the metric scale of the output.
  - The photo location must lie inside the crop. Within about 20 m of the centre is the trained range; this is not a hard limit: in one test with a 35 m offset, the position across the street stayed right, while along the street it was pulled towards the centre.
- **No satellite**: the model also runs on ground and UAV photos alone (2-6 views), but expect somewhat lower accuracy and no metric scale or position on a map.
- **Ground photo** (pinhole): an outdoor street-level photo from a normal lens.
  - The script applies the EXIF orientation.
  - Horizontal field of view 25-100 deg, pitch -10 to +20 deg, roll within 5 deg.
  - Cut panoramas into pinhole views in this field-of-view range; no fisheye images.
- **UAV photo** (pinhole): taken from 45-280 m above ground.
  - Looking down and forward, with the ground filling most of the frame.
  - Horizontal field of view 20-100 deg.
  - A high-altitude view dominated by sky and a distant horizon failed in our tests.
- **Size**: keep the default 504 x 504 network input for every view.
- **Scenes**: towns and cities with buildings, streets and squares work best.

## What to expect and limitations

- Heading and the position across the street are the most reliable outputs.
- Along a straight street the position is ambiguous and tends to drift towards the satellite centre.
- Metric scale comes from the satellite view: metres = model units x (satellite m/px at the network input) / `sat_mpp`. No fixed crop width is needed.

**Observed outside the trained range (single cases, not guarantees)**

- Worked in one case each: a night-time ground photo; an oblique aerial photo from a light aircraft used as the UAV view; a satellite centre 35 m off the camera across the street.
- 400 m satellite crops: the heading held, but the metric scale was off (about 1.8x the depth seen with a 70 m crop).
- Failed or unreliable: a high-altitude drone photo showing the horizon and a distant skyline (heading and position changed between two satellite crops); forest-only satellite crops.
- Not tested: panoramas, fisheye, indoor, rural or desert scenes, and Africa, the Middle East or South Asia.

## License

- **Code**: BSD 3-Clause, see [LICENSE](LICENSE). Some files carry their own upstream licence headers and stay under those licences, including non-commercial ones: the positional-embedding code from CroCo (CC BY-NC-SA 4.0), the DINOv2 code (Apache-2.0) and the camera head adapted from marepo. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Weights**: CC BY-NC 4.0, non-commercial use only, see [MODEL_LICENSE.md](MODEL_LICENSE.md).
- **Sky segmentation**: the SegFormer-B5 weights (`nvidia/segformer-b5-finetuned-ade-640-640`) are not part of this repository; they are downloaded from Hugging Face at run time under NVIDIA's own licence for them (research or evaluation use only).
- **Example images**: each folder in `examples/` lists the licence of its photo and orthophoto in `ATTRIBUTION.md`.

## Citation

```bibtex
@inproceedings{wang2026cross3r,
  title={Seeing Across Skies and Streets: Feedforward 3D Reconstruction from Satellite, Drone, and Ground Images},
  author={Wang, Qiwei and Tuo, Zhongyao and Ze, Xianghui and Shi, Yujiao},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

Cross3R builds on [π³ (Pi3)](https://github.com/yyfz/Pi3), [DINOv2](https://github.com/facebookresearch/dinov2), [CroCo](https://github.com/naver/croco) and [DUSt3R](https://github.com/naver/dust3r). The sky filter uses [SegFormer](https://github.com/NVlabs/SegFormer), and the camera head is adapted from [marepo](https://github.com/nianticlabs/marepo). The project page is based on the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template). We thank the authors of these projects for releasing their code, the Wikimedia Commons photographers whose openly licensed photos are used in `examples/`, and Beeldmateriaal Nederland (PDOK), swisstopo and the Geospatial Information Authority of Japan for their open orthophotos.
