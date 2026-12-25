# KITTI cross-view localisation

Zero-shot localisation of the KITTI left colour camera on a satellite image with the released Cross3R weights. For each
test pair, the network gets a satellite image, turned by an unknown angle (up to 180 degrees) with the camera up to 20 m
from its centre along and across the road, and the ground image. The ground camera's predicted position and heading on
the satellite image are compared with the ground truth.

The pairs and the satellite images are those of the KITTI cross-view benchmark of
[HighlyAccurate](https://github.com/YujiaoShi/HighlyAccurate) (Shi and Li, 2022). The ground images are the
official KITTI raw images.

## Data

1. **KITTI raw data and satellite images**: our prepared KITTI folder on Google Drive, released with
   [BevSplat](https://github.com/wangqww/BevSplat): **[KITTI (Google Drive)](https://drive.google.com/drive/folders/1jYinXNmEzcUO3JBiAHtrlF9AUOtljc2v)**. It is one archive in 164
   parts (701.5 GB compressed, about 860 GB restored): download the whole folder and restore it as its
   `RESTORE_DATASETS.txt` or the
   [BevSplat instructions](https://github.com/wangqww/BevSplat/blob/main/docs/reproduction-files.md#kitti) say. The
   restored `KITTI` folder is `KITTI_ROOT`. This evaluation reads its `raw_data/` (the official KITTI raw images,
   OXTS and calibration, stored by date) and `satmap/` (the satellite images of the benchmark); the other folders in
   it are not used.
2. **Split files**: `test1_files.txt` (3,773 pairs) and `test2_files.txt` (7,542 pairs) from HighlyAccurate's
   [`dataLoader/`](https://github.com/YujiaoShi/HighlyAccurate/tree/main/dataLoader); BevSplat's
   [`dataLoader/`](https://github.com/wangqww/BevSplat/tree/main/dataLoader) has the same two files. The script
   checks their sha256 and refuses other files (`--allow-split-mismatch` overrides this).

The raw data and the satellite images can also be taken from their original sources: the synced + rectified data of
the drives named in the split file and the calibration file of each date from the
[KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php), stored by date as the KITTI download
scripts do; and the satellite images from the authors of HighlyAccurate, who distribute them on request (a Google
Form, research e-mail address required; see the
[HighlyAccurate README](https://github.com/YujiaoShi/HighlyAccurate#experiment-dataset)), with the `satmap` folder
put next to `raw_data`.

KITTI is licensed under CC BY-NC-SA 3.0. The split files and the satellite images are not included in this
repository; their licence terms are those of HighlyAccurate.

```
KITTI_ROOT/
  raw_data/
    2011_09_26/
      calib_cam_to_cam.txt
      2011_09_26_drive_0005_sync/
        image_02/data/0000000048.png ...
        oxts/data/0000000048.txt ...
    2011_09_28/ 2011_09_29/ 2011_09_30/ 2011_10_03/
  satmap/
    2011_09_26/2011_09_26_drive_0005_sync/0000000048.png ...
```

## Run

From the repository root, with the weights downloaded as in the main README:

```bash
python eval/kitti/eval_kitti.py --weights weights/cross3r --kitti-root KITTI_ROOT \
    --split-file HighlyAccurate/dataLoader/test2_files.txt --out outputs/kitti_test2 --form pad81
```

`--form pad81` is the default and the form of the numbers below; it is written out here for clarity.

On several GPUs, run one shard per GPU, then merge:

```bash
for g in 0 1 2; do
  python eval/kitti/eval_kitti.py --weights weights/cross3r --kitti-root KITTI_ROOT \
      --split-file HighlyAccurate/dataLoader/test2_files.txt --out outputs/kitti_test2 --form pad81 \
      --shard $g/3 --gpu $g &
done; wait
python eval/kitti/merge.py --out outputs/kitti_test2
```

Use a fresh `--out` folder for each run: a shard refuses to start when the folder holds shard settings of another shard
count, and `--overwrite` replaces only the files of the same shard.

Figures (two pairs each from the best, middle and worst quarter of the position errors, picked with a fixed seed):

```bash
python eval/kitti/visualize.py --results outputs/kitti_test2 --outdir outputs/kitti_test2_figures
```

The figures read the data from the paths stored in the run's `run_info.json`; if the data has moved, pass
`--kitti-root` (the ground images are then read from `KITTI_ROOT/raw_data`) and, for ground images elsewhere,
`--ground-root`.

| Output | Content |
|---|---|
| `shard_<i>_of_<n>.jsonl` | one row per pair: errors, true and predicted position and heading on the satellite input |
| `shard_<i>_of_<n>.json` | the settings of the shard |
| `metrics.json` | the metrics below |
| `run_info.json` | input form, split file and its sha256, ground image folder, weights, horizontal field of view of the ground input by date (`ground_hfov_deg`) |

Arguments: `--form` (input form, below), `--shard i/n`, `--gpu`, `--limit N` (first N pairs, for a quick check),
`--ground-root` and `--ground-subdir` (where the ground images are read; default `KITTI_ROOT/raw_data` and
`image_02/data`).

## Input forms

The network takes all views at one size, so the satellite input has the size of the ground input.

| `--form` | Both views | Ground input | Ground field of view (2011_09_26) |
|---|---|---|---|
| `paper` | 252 x 504 | resized to height 252, centre 504 columns | 55 x 29 deg |
| `square` | 504 x 504 | resized to height 504, centre 504 x 504 | 29 x 29 deg |
| `pad55` | 504 x 504 | the `paper` ground input, padded above and below with black | 55 x 29 deg |
| `pad81` (default) | 504 x 504 | the whole image resized to width 504, padded above and below with black | 81 x 29 deg |

The satellite input is the centre of the 512 x 512 benchmark window: 252 x 504 pixels (49 x 99 m) for `paper`,
504 x 504 pixels (99 x 99 m) for the others. Cross3R's training inputs were never padded, so the padded forms are
outside its training distribution.

## Metrics

Position error is the distance between the true and the predicted camera position on the satellite input, in metres;
the predicted position uses the network's own satellite scale (`sat_mpp`). Heading error is the angle between the
true and the predicted viewing direction projected on the ground (0-180 degrees). Lateral and longitudinal errors are
the components of the position error across and along the true heading.

| Key | Meaning |
|---|---|
| `MeterError-Ground-Mean`, `-Med` | position error, mean and median (m) |
| `YawError-Ground-Mean`, `-Med` | heading error, mean and median (deg) |
| `Lateral-R@{1,3,5}m-Ground` | % of pairs with lateral error below 1 / 3 / 5 m |
| `Longitudinal-R@{1,3,5}m-Ground` | % of pairs with longitudinal error below 1 / 3 / 5 m |
| `Orientation-R@{1,3,5}deg-Ground` | % of pairs with heading error below 1 / 3 / 5 deg |

## Runtime

One NVIDIA GeForce RTX 4090 with no other process on the card (PyTorch 2.5.1, CUDA 12.4), the first 300 pairs of Test 2
in the default form `pad81` (`--limit 300`, one process):

| | |
|---|---|
| network time per pair (`model.predict`, with CUDA synchronisation) | 0.17 s mean, 0.17 s median; the first pair, with the warm-up, 1.15 s |
| the 300 pairs, with reading and preparing the images and the scoring | 98 s (0.33 s per pair) |
| the whole process, with loading the weights | 102 s |
| peak GPU memory | 3,602 MiB allocated by PyTorch (`peak_gpu_mib` in the shard settings); 4,298 MiB for the process in `nvidia-smi` |

## Results

The numbers of the released weights with this code: input form `pad81` (the default), the official KITTI images, seed
1111, the metrics above.

The input, as `kitti_data.py` builds it:

- Ground: the whole official KITTI left colour image (`image_02/data`), resized to width 504 with the aspect kept
  (152 or 153 rows, by date) and pasted in the vertical middle of a black 504 x 504 canvas; horizontal field of view about
  81 degrees (81.4 on 2011_09_26).
- Satellite: 504 x 504 pixels at 0.196 m per pixel (98.7 x 98.7 m), the centre of the benchmark's 512 x 512 window.
  For each pair the split file turns the window by up to ±180 degrees and places the camera up to ±20 m from its
  centre along and across the heading.

| Split | Pairs | Position error mean / median (m) | Heading error mean / median (deg) | Lateral R@1 / 3 / 5 m (%) | Longitudinal R@1 / 3 / 5 m (%) | Orientation R@1 / 3 / 5 deg (%) |
|---|---|---|---|---|---|---|
| Test 2 | 7,542 | 4.22 / 2.48 | 4.40 / 1.67 | 59.89 / 93.48 / 97.28 | 24.87 / 65.66 / 80.97 | 32.23 / 74.42 / 90.45 |
| Test 1 (used to choose the form) | 3,773 | 5.16 / 2.89 | 8.25 / 2.08 | 50.97 / 85.87 / 93.82 | 22.21 / 59.21 / 74.40 | 26.13 / 64.46 / 82.40 |

Test 1 served to choose the input form: the four forms above were evaluated on Test 1, and `pad81`, with the lowest
median position error, became the default. Its Test 1 numbers are therefore those of the split the choice was made on;
Test 2 played no part in the choice.

## Comparison with published results

Cross3R is never trained on KITTI: no KITTI data are used in its training. The tables put its Test 2 and Test 1 numbers
next to Table 1 of Loc2 (ICLR 2026), Table 3 of SliceMatch (2023) and the KITTI table of BevSplat. The methods
there are trained on KITTI, with the orientation of the ground camera known up to ±10 degrees, or unknown
(±180 degrees), in training and in testing. Cross3R is evaluated with the full ±180 degrees.

### Test 2 (cross-area)

Among the ±180 degree methods, Cross3R is best in all ten columns. Its mean (4.22 m) and median (2.48 m) localisation
errors are also lower than those of every ±10 degree method, BevSplat (6.20 / 2.51 m) included, and its longitudinal
recall at 5 m (80.97%) is higher than that of every ±10 degree method that reports it (best: HC-Net, 76.46%). In the
other seven columns (lateral recall at 1 and 5 m, longitudinal recall at 1 m and the four orientation columns), the best
±10 degree method, which knows the orientation up to ±10 degrees, is ahead of Cross3R. BevSplat reports recall at 3 m
instead (note a): there Cross3R is ahead in longitudinal recall (65.66% vs 60.45%) and behind in lateral recall (93.48%
vs 95.17%).

| Method | Loc. mean (m) ↓ | Loc. median (m) ↓ | Lateral R@1m (%) ↑ | Lateral R@5m (%) ↑ | Long. R@1m (%) ↑ | Long. R@5m (%) ↑ | Orien. mean (°) ↓ | Orien. median (°) ↓ | Orien. R@1° (%) ↑ | Orien. R@5° (%) ↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***±10°, trained on KITTI*** | | | | | | | | | | |
| GGCVT ᵉ | - | - | 57.72 | 91.16 | 14.15 | 45.00 | - | - | 98.98 | 100.00 |
| CCVPE | 9.16 | 3.33 | 44.06 | 90.23 | 23.08 | 64.31 | 1.55 | 0.84 | 57.72 | 96.19 |
| HC-Net | 8.47 | 4.57 | 75.00 | 97.76 | 58.93 | 76.46 | 3.22 | 1.63 | 33.58 | 83.78 |
| DenseFlow | 7.97 | 3.52 | 54.19 | 91.74 | 23.10 | 61.75 | 2.17 | 1.21 | 43.44 | 89.31 |
| FG² ᵈ | 7.31 | 4.15 | 37.89 | 85.65 | 21.98 | 60.77 | 3.62 | 2.37 | 23.03 | 77.84 |
| Loc2 | 5.60 | 3.01 | 45.29 | 92.43 | 27.01 | 68.26 | 3.32 | 2.12 | 26.03 | 80.68 |
| BevSplat (λ1 = 1) ᵃ | 6.20 | 2.51 | 51.45 | - | 27.41 | - | 0.33 | 0.28 | 99.99 | - |
| ***±180°, trained on KITTI*** | | | | | | | | | | |
| SliceMatch ᶜ | 14.85 | 11.85 | 24.00 | 72.89 | 7.17 | 33.12 | 23.64 | 7.96 | 31.69 | 31.69 |
| CCVPE | 13.94 | 10.98 | 23.42 | 60.46 | 11.81 | 42.12 | 77.84 | 63.84 | 3.14 | 14.56 |
| Loc2 | 11.71 | 9.11 | 13.64 | 50.88 | 14.04 | 50.73 | 55.18 | 33.23 | 2.53 | 12.78 |
| ***±180°, zero-shot (never trained on KITTI)*** | | | | | | | | | | |
| Cross3R (ours) ᵇ | **4.22** † | **2.48** † | **59.89** | **97.28** | **24.87** | **80.97** † | **4.40** | **1.67** | **32.23** | **90.45** |

### Test 1 (same-area)

The other methods in this table are trained on KITTI images of the same area as Test 1; Cross3R is not trained on any
KITTI data. Test 1 was also used to choose Cross3R's input form (see Results), so it is not a blind test for Cross3R.

Among the ±180 degree methods, Cross3R is best in 4 of 10 columns, the four orientation columns: mean and median
orientation error (8.25 and 2.08 degrees; next best SliceMatch, 8.71 and 4.42 degrees) and orientation recall at 1
and 5 degrees (26.13% and 82.40%; next best SliceMatch, 11.35% and 55.82%). It is second, behind Loc2, in mean and
median localisation error (5.16 / 2.89 m against 1.85 / 1.31 m), lateral recall at 5 m (93.82% against 97.80%) and
longitudinal recall at 5 m (74.40% against 97.48%). It is third, behind Loc2 and CCVPE, in lateral recall at 1 m
(50.97% against 62.18% and 53.30%) and longitudinal recall at 1 m (22.21% against 59.37% and 25.84%). Every ±10 degree
method is ahead of Cross3R in every column it reports (BevSplat also in its recall at 3 m and 3 degrees, note a), with
one exception: in longitudinal recall at 5 m, Cross3R (74.40%) is ahead of GGCVT (62.18%). No Cross3R value is the best
among all rows, so this table has no †.

| Method | Loc. mean (m) ↓ | Loc. median (m) ↓ | Lateral R@1m (%) ↑ | Lateral R@5m (%) ↑ | Long. R@1m (%) ↑ | Long. R@5m (%) ↑ | Orien. mean (°) ↓ | Orien. median (°) ↓ | Orien. R@1° (%) ↑ | Orien. R@5° (%) ↑ |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| ***±10°, trained on KITTI*** | | | | | | | | | | |
| GGCVT ᵉ | - | - | 76.44 | 98.89 | 23.54 | 62.18 | - | - | 99.10 | 100.00 |
| CCVPE | 1.22 | 0.62 | 97.35 | 99.71 | 77.13 | 97.16 | 0.67 | 0.54 | 77.39 | 99.95 |
| HC-Net | 0.80 | 0.50 | 99.01 | 99.73 | 92.20 | 99.25 | 0.45 | 0.33 | 91.35 | 99.84 |
| DenseFlow | 1.48 | 0.47 | 95.47 | 99.79 | 87.89 | 94.78 | 0.49 | 0.30 | 89.40 | 99.31 |
| FG² ᵈ | 0.75 | 0.51 | 95.81 | 99.66 | 92.50 | 99.05 | 0.93 | 0.66 | 67.27 | 98.91 |
| Loc2 | 1.13 | 0.77 | 93.59 | 99.97 | 71.51 | 98.17 | 1.97 | 1.43 | 36.68 | 92.84 |
| BevSplat (λ1 = 1) ᵃ | 2.87 | 2.06 | 52.90 | - | 35.62 | - | 0.33 | 0.28 | 99.99 | - |
| ***±180°, trained on KITTI*** | | | | | | | | | | |
| SliceMatch | 9.39 | 5.41 | 39.73 | 87.92 | 13.63 | 49.22 | 8.71 | 4.42 | 11.35 | 55.82 |
| CCVPE | 6.88 | 3.47 | 53.30 | 85.13 | 25.84 | 68.49 | 15.01 | 6.12 | 8.96 | 42.75 |
| Loc2 | **1.85** | **1.31** | **62.18** | **97.80** | **59.37** | **97.48** | 9.70 | 6.17 | 9.46 | 41.64 |
| ***±180°, zero-shot (never trained on KITTI)*** | | | | | | | | | | |
| Cross3R (ours) ᵇ | 5.16 | 2.89 | 50.97 | 93.82 | 22.21 | 74.40 | **8.25** | **2.08** | **26.13** | **82.40** |

### Legend, sources and notes (both tables)

**Bold**: best among the ±180 degree rows. †: Cross3R's value is the best among all rows that report the column. "-":
not reported.

Sources:
- All rows except SliceMatch, BevSplat and Cross3R: Table 1 of Z. Xia, C. Xu and A. Alahi, *Loc2: Interpretable
  Cross-View Localization via Depth-Lifted Local Feature Matching*, ICLR 2026
  ([paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/ac895e51849bfc99ae25e054fd4c2eda-Paper-Conference.pdf),
  [code](https://github.com/vita-epfl/Loc2)): its cross-area rows for Test 2 and its same-area rows for Test 1. The row
  "Loc2" is "Ours" in that table.
- SliceMatch: Table 3 of T. Lentsch, Z. Xia, H. Caesar and J. F. P. Kooij, *SliceMatch: Geometry-guided Aggregation
  for Cross-View Pose Estimation*, 2023 ([arXiv:2211.14651v3](https://arxiv.org/abs/2211.14651v3); the CVF open
  access copy prints the same rows): its rows without an orientation prior ("X" in its Prior column), the Cross row for
  Test 2 and the Same row for Test 1. The Test 2 row is also Loc2 Table 1's cross-area ±180° SliceMatch row. Loc2
  Table 1's same-area ±180° SliceMatch row (7.96 / 4.39 m mean / median localisation error) is SliceMatch's Same row
  with its 20° orientation prior, not its row without a prior, so it is not used here.
- BevSplat: the KITTI table, its Cross-Area row for Test 2 and its Same-Area row for Test 1 (lambda1 = 1 in both), of
  *BevSplat: Resolving Height Ambiguity via Feature-Based Gaussian Primitives for Weakly-Supervised Cross-View
  Localization*, [arXiv:2502.09080v4](https://arxiv.org/abs/2502.09080v4).
- Cross3R: the released weights with this code (`--form pad81`, the default), all 7,542 Test 2 pairs and all 3,773
  Test 1 pairs, the numbers of Results above; orientation R@5 deg is computed by `merge.py` like the other recalls.

Notes:
- a. BevSplat is weakly supervised: it is trained on KITTI without ground-truth poses, with orientation noise of
  ±10 degrees and a location search range of about 56 x 56 m. With lambda1 = 1 it adds a loss on noisy location labels;
  this is its row with the lower localisation error on both tests (with lambda1 = 0: 7.05 / 3.22 m cross-area,
  5.82 / 2.85 m same-area). It reports recall at 3 m and 3 degrees, not at 5 m and 5 degrees (lateral R@3m,
  longitudinal R@3m and orientation R@3deg: 95.17, 60.45 and 100.00 cross-area; 94.24, 76.57 and 100.00 same-area),
  so its R@5 cells are "-". Its orientation cells come from the rotation estimator it takes over from G2SWeakly.
- b. In both tests, each pair turns the satellite image by the angle in the benchmark's split file, spread over the
  full ±180 degrees, and places the camera up to ±20 m from the satellite centre along and across its heading. The
  input form is the one described in Results.
- c. SliceMatch prints orientation R@1° and R@5° both as 31.69% in its cross-area row without a prior (Table 3), and so
  do Loc2 Table 1 and Table 2 of CCVPE ([arXiv:2303.05915v3](https://arxiv.org/abs/2303.05915v3)). The two cells are
  kept as printed.
- d. The FG² rows are those of Loc2 Table 1. FG²'s own KITTI table, Table 2 of Z. Xia and A. Alahi, *FG²: Fine-Grained
  Cross-View Localization by Fine-Grained Feature Matching*, 2025
  ([arXiv:2503.18725v1](https://arxiv.org/abs/2503.18725v1)), with an orientation prior whose noise is within
  ±10 degrees, reports other values in all ten cross-area cells and in nine of the ten same-area cells: mean / median
  localisation error 7.45 / 4.03 m cross-area (Test 2) and 0.75 / 0.52 m same-area (Test 1). Every statement in this
  README holds with either row.
- e. GGCVT's cells are row "Ours" of Table 4 of Y. Shi, F. Wu, A. Perincherry, A. Vora and H. Li, *Boosting 3-DoF
  Ground-to-Satellite Camera Localization Accuracy via Geometry-Guided Cross-View Transformer*, ICCV 2023
  ([arXiv:2307.08015v3](https://arxiv.org/abs/2307.08015v3)), whose caption reads "Performance comparison on KITTI and
  Ford Multi-AV with 20° orientation noise". Loc2 Table 1 lists them under ±10°, and so does this README.
