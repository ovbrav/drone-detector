# External test set: Svanström drone detection dataset

A second, independent test set: video from a different team, camera, country and labelling
process than anything in training. Used only for testing, never for training or for picking
settings. The data itself is git-ignored; this file and `scripts/prepare_external.py` rebuild it.

## Source and licence

- **Drone detection dataset**, Fredrik Svanström, Cristofer Englund and Fernando Alonso-Fernandez,
  Halmstad University, Sweden (2020).
  <https://github.com/DroneDetectionThesis/Drone-detection-dataset>, archived on Zenodo as record
  [5500576](https://zenodo.org/records/5500576) (`Drone-detection-dataset-v1.0.0.zip`, 311 MB).
- Licence: **CC0-1.0** (public-domain dedication). It can be used for any purpose, commercial and
  defence included, without conditions.

## Citation

The authors ask for either of:

- Svanström F. (2020). *Drone Detection and Classification using Machine Learning and Sensor Fusion*.
  Master's thesis, Halmstad University. [PDF](https://hh.diva-portal.org/smash/get/diva2:1434532/FULLTEXT02.pdf)
- Svanström F., Englund C. and Alonso-Fernandez F. (2020). *Real-Time Drone Detection and Tracking With
  Visible, Thermal and Acoustic Sensors*. ICPR 2020. [arXiv:2007.07396](https://arxiv.org/abs/2007.07396)

## What is used

- Only the **285 visible-light videos** (640x512 px, 30 fps): 114 drone, 59 airplane, 51 bird,
  61 helicopter. The infrared videos and audio are not used.
- Labels: one MATLAB `groundTruth` `.mat` file per video. These are MATLAB objects that
  `scipy.io.loadmat` cannot open, so they are read with the `mat-io` package. Boxes are MATLAB
  `[x y w h]` with 1-based pixels; the converter shifts them to 0-based and clips them to the frame.
- Distance bin (close / medium / distant) per video, from `Video_dataset_description.xlsx`.
- **Every 10th frame** is kept:
  - **Drone videos:** frames with a labelled drone are **positives** (only the drone class is scored).
  - **Airplane, bird and helicopter videos:** frames where that object is labelled and no drone is
    labelled are **hard negatives**. Any detection on them is a false alarm.
  - 8 sampled frames had no labelled object (it was out of view) and were skipped.

## Frame counts

| Class | Close | Medium | Distant | Total |
|---|---|---|---|---|
| Drone (positives) | 663 | 2,155 | 791 | **3,609** frames, 3,692 boxes |
| Airplane | 544 | 543 | 800 | 1,887 |
| Bird | 321 | 673 | 632 | 1,626 |
| Helicopter | 861 | 758 | 315 | 1,934 |
| **All hard negatives** | | | | **5,447** |
| **Total** | | | | **9,056** |

`results_external/spotcheck_boxes.jpg` shows 12 converted drone boxes (4 per distance bin) drawn on
their frames, with a zoomed inset; all 12 sit on the drone.

## Box style: why two IoU bars

The dataset's boxes are drawn with a wide margin around the object, often two to three times its
width (see the spot-check image), while both models draw tight boxes. At the usual bar (a hit needs IoU >= 0.5
with the label) many correct detections therefore count as a miss *and* a false box. Results on this
set are reported at **IoU 0.5** (standard, comparable to other benchmarks) and at **IoU 0.1**
("found the drone": the box lands on it). False alarms on hard negatives don't depend on IoU.

## Leakage check

`scripts/check_external_leakage.py` compares every external frame with all 75,134 Seraphim train
images (which include the 20,000 used for training and the 2,000 for validation), the 1,890 + 210
drone-free training photos as linked from `data/subset_v2`, and the 8,349 Seraphim test images.
Seraphim images were padded to 640x640, so each frame is also compared after padding it to a square.

- **Stage 1**, the repo's usual 64-bit dHash test (distance <= 4), flags 2,716 frames. On inspection
  (`results_external/leakage_pairs_coarse.jpg`) these are different plain-sky photos: smooth sky gives
  near-identical 9x8 fingerprints. They match Seraphim *test* images just as often, and those were never
  trained on.
- **Stage 2** correlates image *detail* (grey thumbnail minus a heavy blur, so the sky gradient drops
  out). A built-in self-test shows it catches 50 of 50 resized, padded, JPEG-recompressed copies of
  external frames (correlation >= 0.997), and 36 of 50 frames from 10 frames later in the same clip.
- **Result: 0 of 9,056 external frames match any Seraphim image** at a correlation bar of 0.8. The
  highest correlation among all stage 1 candidates is 0.75: a helicopter frame against a fixed-wing
  drone photo, visibly different (`results_external/leakage_pairs_closest.jpg`). The right-hand images
  in both pair sheets are Seraphim training images (CC BY 4.0).

## How to rebuild

```bash
mkdir -p data/external_svanstrom/_raw && cd data/external_svanstrom/_raw
curl -L -o dd.zip "https://zenodo.org/api/records/5500576/files/DroneDetectionThesis/Drone-detection-dataset-v1.0.0.zip/content"
unzip -q dd.zip && cd ../../..
pip install mat-io openpyxl opencv-python-headless
python scripts/prepare_external.py \
    --raw data/external_svanstrom/_raw/DroneDetectionThesis-Drone-detection-dataset-e7a6eaf/Data \
    --out data/external_svanstrom
python scripts/check_external_leakage.py --min-correlation 0.8 \
    --train data/subset_v2/train/images data/subset_v2/val/images data/raw/train/images data/raw/test/images
```

Output: `images/` (JPEG frames), `labels/` (YOLO format, class 0 = drone, empty file for hard
negatives), `manifest.csv` (clip, class, role, distance bin, frame number, box counts),
`annotations_coco.json` and `stats.json`.
