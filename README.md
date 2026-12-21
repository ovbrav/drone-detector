# Drone Detector

A computer-vision model that finds drones in photos and video, with a web demo anyone can try.
I fine-tuned a YOLO26 object detector on a public dataset of labeled drone images, trained it on my
own Mac Studio, measured it on 8,349 images it never saw, found that it mistook planes and birds for
drones, and retrained it to fix that.

**[Live demo](https://huggingface.co/spaces/ovbrav/drone-detector)** (runs in your browser) · [Full results](results_v3/metrics.md) · [External test + RF-DETR](#external-test-and-a-license-clean-rf-detr-model) · [How it works](#how-it-works) · [What went wrong](#failure-analysis)

![Demo: uploading images and getting drone boxes back](docs/demo.gif)

<sub>Recorded with the earlier v2 model and the first version of the demo page, so its on-screen numbers (19% false alarms) are v2's. The live demo now runs v3 in the browser; current numbers are in the table below.</sub>

## Results at a glance

| | v1: drones only | v2: + drone-free photos | **v3: v2 trained longer (shipped)** |
|---|---|---|---|
| Precision on drone test set (boxes that are real drones) | 95.5% | 95.1% | 95.5% |
| Recall on drone test set (drones it finds) | 93.5% | 90.1% | 92.8% |
| Recall for small drones (under 32x32 px) | 92.2% | 89.9% | 91.7% |
| mAP50 / mAP50-95 | 96.0% / 67.5% | 94.7% / 63.6% | 95.8% / 67.3% |
| **False alarms on 1,050 drone-free photos** (birds, planes, kites) | **68.7%** | **18.8%** | **4.5%** |
| False alarms at confidence 0.5 | 47.1% | 8.9% | 2.3% |

**On outside footage the false-alarm rate is far worse.** On video from another team, v3 raises a false alarm on 75% of
frames showing airplanes, birds or helicopters ([external test](#external-test-and-a-license-clean-rf-detr-model)).
The 4.5% holds only for COCO photos like the drone-free ones it was trained on.

All numbers are at the app's default confidence of 0.25 unless noted, on held-out images that
were never used for training or for picking settings. Full tables: [v1](results/metrics.md) · [v2](results_v2/metrics.md) · [v3](results_v3/metrics.md).

### Speed: deployment formats on an Apple M5 Max (measured on v2)

| Format | Runs on | Size | ms / image | FPS | mAP50* |
|---|---|---|---|---|---|
| PyTorch | CPU | 5.5 MB | 19.6 | 51 | 93.3% |
| PyTorch | Apple GPU (MPS) | 5.5 MB | 5.5 | 181 | 93.3% |
| ONNX | CPU | 9.9 MB | 13.0 | 77 | 92.7% |
| Core ML FP16 | Neural Engine / GPU | 5.0 MB | 4.7 | 212 | 92.6% |
| **Core ML INT8** | Neural Engine / GPU | **2.7 MB** | **4.5** | **222** | 92.5% |

\*mAP50 on a fixed 1,000-image test sample, used to check that faster formats don't lose accuracy.
Times are end to end (resize + model + box decoding), median of 200 images, one at a time.
Core ML with 8-bit weights is half the size of FP16 and 4x faster than PyTorch on the CPU, at a cost of
0.8 points of mAP50. Details: [results_v2/speed.md](results_v2/speed.md). v3 has the same architecture and
size as v2, so its speed is the same.

### What the numbers mean

- **Precision**: when the model draws a box, how often a drone is really there. Low precision means false alarms.
- **Recall**: of all the real drones, how many the model found. Low recall means missed drones.
- **mAP50**: the standard object-detection score. It averages precision across all recall levels,
  counting a box as correct if it overlaps the true drone by at least 50% (IoU of 0.5 or more).
  mAP50-95 also rewards tight boxes.
- **False-alarm rate**: the share of drone-free photos where the model drew at least one box.
- **The confidence slider** in the app trades one for the other. On v3, 0.25 gives 95.5% precision and
  92.8% recall. At 0.5 you get 97.7% precision and only 2.3% false alarms, but recall falls to 87.9%.

## The story: fixing false alarms

**v1** learned from 20,000 images, every one of which contains a drone. On the drone test set it looked
excellent: 95.5% precision, 93.5% recall. But the dataset has no images *without* a drone, so it could
never measure false alarms. I built a second test set: 1,050 photos of birds, airplanes and kites from
the COCO dataset, with no drones in them. **v1 drew a "drone" box on 69% of them** (80% of the airplanes).
It had learned "flying thing in the sky = drone."

**v2** fine-tunes v1 with 2,100 *more* drone-free photos mixed in as "background" images (empty label
files, so every box on them counts as a mistake during training). These are different photos from the
1,050 test photos; the code checks that no file overlaps. Result: **false alarms fell from 69% to 19%**,
birds from 65% to 15%, kites from 61% to 10%. The cost was 3.4 points of recall on the drone test set.

A drone detector that cries wolf at every airplane isn't useful, so v2 replaced v1.

**v3: v2 had stopped too early.** In a [follow-up experiment on synthetic training data](https://github.com/ovbrav/drone-synth)
I needed a fair control: v2 trained for 10 more epochs on exactly the same data, with no synthetic
images. That control beat v2 on everything: **false alarms fell from 18.8% to 4.5%** (airplanes 31% to
4%, birds 15% to 8%, kites 10% to 1%), and recall *rose* from 90.1% to 92.8%. Nothing new was added; v2's
training had simply been cut short. v2 ran with a patience of 5 epochs: its validation mAP dipped in
epochs 3-4, so early stopping ended it at epoch 6, just as
it was recovering. Given 10 more epochs, validation mAP50 kept climbing (94.2% to 95.6%). And because
the validation set contains no drone-free photos, it never showed how much false alarms were still
falling. (The synthetic data itself helped little once all the real data was in, which is the main
finding of that repo.) Before shipping it I re-checked the
drone-free test photos against every training and validation image: no shared files, and the 40 that
hash-matched were different photos of similar plain skies. With those 40 left out (re-run on CPU), v3
still false-alarms on 4.0% against v2's 19.2%. I ship v3.

## External test and a license-clean RF-DETR model

Two questions the numbers above can't answer: does the detector hold up on footage from somewhere
else entirely, and can it be built without the AGPL? To find out, I added an outside test set and
trained a second model on the same data with an Apache-2.0 architecture. **v3 stays the default** in
the app, the CLI and the demo; nothing about the shipped model changed.

**External test set.** Svanström et al.'s *Drone detection dataset* (Halmstad University, CC0):
every 10th frame of its 285 visible-light videos. That gives 3,609 drone frames and 5,447 frames of
airplanes, birds and helicopters with no drone in them (hard negatives). Different team, camera,
country and labelling process; never used for training or for picking settings. A leakage check
found no frame that appears in Seraphim. Details, frame counts and citation:
[data/EXTERNAL.md](data/EXTERNAL.md).

**RF-DETR Small** (Roboflow's detection transformer, Apache-2.0) was fine-tuned on exactly v3's
training images (20,000 Seraphim + 1,890 drone-free COCO photos) at 512 px. It ran for 16 epochs
(6.6 hours on the M5 Max GPU) until early stopping on validation mAP. Its confidence threshold, 0.45,
was picked on the validation set (best F1), the same rule that would put v3 at 0.30; v3 is shown at
its shipped 0.25. Every number below comes from one scoring script for both models
([scripts/score_predictions.py](scripts/score_predictions.py)), so mAP here is pycocotools' and
slightly lower than the Ultralytics figures above.

| | **YOLO v3 (shipped)** | **RF-DETR Small** |
|---|---|---|
| **Seraphim test** (8,349 images): precision / recall | 95.5% / 92.8% | **97.3% / 96.4%** |
| Recall, small drones (under 32x32 px) | 91.7% | **94.6%** |
| mAP50 / mAP50-95 | 95.0% / 66.3% | **97.1% / 70.2%** |
| **COCO drone-free photos** (1,050): false alarms | 4.5% | **0.7%** |
| airplane / bird / kite | 4.3% / 7.7% / 1.4% | 0.6% / 1.1% / 0.3% |
| **External drones** (3,692), IoU 0.5: precision / recall | 16.9% / 15.7% | 16.1% / 15.0% |
| mAP50 / mAP50-95 | **16.6% / 4.4%** | 10.2% / 2.5% |
| External drones, IoU 0.1 ("found it"): precision / recall | 92.9% / 86.2% | 93.6% / 86.8% |
| Recall by distance (IoU 0.1): close / medium / distant | 96.4% / 90.2% / 66.4% | 95.3% / 90.5% / 69.3% |
| **External hard negatives** (5,447): false alarms | **75.3%** | 78.0% |
| airplane / bird / helicopter | **70.4%** / 69.3% / **85.1%** | 74.8% / 69.4% / 88.5% |
| External false alarms at confidence 0.75 | **6.2%** | 29.8% |
| Speed, CPU, PyTorch, 1 image (ms) | **24** | 74 |
| Speed, CPU, ONNX Runtime, 1 image (ms) | **14** | 65 |
| Speed, Apple GPU (MPS) | 5.5 ms (v2, above) | not measured |
| Input size / ONNX file | 640 px / **9.9 MB** | 512 px / 114 MB |
| Model licence (code + weights) | AGPL-3.0 | **Apache-2.0** |

Results files: [results_external/yolo_v3.json](results_external/yolo_v3.json),
[results_rfdetr/metrics.json](results_rfdetr/metrics.json) (same as `results_external/rfdetr.json`),
threshold choice in [results_rfdetr/val_threshold.json](results_rfdetr/val_threshold.json), speed in
[results_rfdetr/](results_rfdetr). CPU times are medians over 200 Seraphim test images, end to end, and
were measured while another training job was using the GPU and some CPU. Treat them as relative, not
absolute. RF-DETR was not timed on the Apple GPU.

What this shows:

- **On data like its training data, RF-DETR is clearly better**: +3.6 points of recall at higher
  precision, +3.9 points of mAP50-95, and false alarms on COCO drone-free photos down from 4.5% to 0.7%.
- **On the external set, neither model is good, and RF-DETR is not better.** Both find most drones
  (86-87% at IoU 0.1; distant drones are the weak spot at 66-69%). Both raise a false alarm on three
  in four frames of airplanes, birds and helicopters, so far from the 1-5% on COCO photos. RF-DETR is
  slightly worse there (78.0% vs 75.3%) and much more confident about its mistakes: at confidence
  0.75 it still fires on 29.8% of those frames, v3 on 6.2%. My reading: COCO's birds and planes mostly
  fill more of the frame, while the external ones are small specks against open sky, which is exactly
  what a far-away drone looks like. Telling them apart at that size needs training data like it. The low IoU 0.5 scores
  are mostly a labelling difference: the external boxes have a wide margin and both models draw
  tight boxes (see [data/EXTERNAL.md](data/EXTERNAL.md)).
- **RF-DETR is 3-5x slower on CPU and its ONNX file is 11x larger**, which matters for the
  in-browser demo.

![External failures: v3 left, RF-DETR right, same frames](results_external/failures.jpg)

Random examples (fixed seed, not cherry-picked) of each external failure type: an airliner, a bird and
a helicopter flagged as drones, and a distant drone (green label box) that neither model finds. YOLO v3
on the left, RF-DETR on the right. Frames: Svanström dataset, CC0.

### Why license-clean

YOLO26 and the Ultralytics library are AGPL-3.0. Anyone who ships a product or service built on them
must publish their whole source code under the AGPL, or buy an Ultralytics enterprise licence. RF-DETR's
Nano, Small, Medium and Large models and its library are Apache-2.0, which allows closed-source,
commercial and defence use. The RF-DETR path here ([dronedet/rfdetr_*.py](dronedet), its own
environment in [requirements-rfdetr.txt](requirements-rfdetr.txt)) imports no Ultralytics code. The
other RF-DETR sizes (Atto through 2XLarge) are under Roboflow's separate, non-open licence and are not
used.

**Data caveat:** the model *code and weights licence* is clean, but the training *data* still matters.
Seraphim is CC BY 4.0 (fine with attribution). 1,283 of the 1,890 COCO drone-free training photos are
Flickr images under non-commercial licences (CC BY-NC, BY-NC-SA, BY-NC-ND). Whether training on NC
images restricts the resulting weights is legally unsettled. For a model meant for commercial or defence
use, retrain with only the commercially usable COCO photos (CC BY, CC BY-SA, no known copyright, US
government; `license` 4, 5, 7, 8 in the manifest) or another permissive source of hard negatives.

## Failure analysis

![Examples of misses and false alarms](docs/failures.jpg)

Green boxes are the human labels; red boxes are the model's. I looked through random samples of
each kind of error ([v2 examples](results_v2/examples), [v3 examples](results_v3/examples)). Airliner photo: COCO 2017 / Flickr, CC BY-SA 2.0
([credits](results_v2/examples/negatives/CREDITS.md)); the rest are from the Seraphim dataset (CC BY 4.0).

- **Tiny drones get missed.** A drone a few pixels wide over a busy background is the hardest case. Recall
  drops from 94.0% for large drones to 91.7% for small ones (v3).
- **Airliners seen from below are the worst false alarm** in the example gallery. With v2, 31% of airplane photos
  triggered it; with v3, 4.3% of COCO airplane photos do, but 70% of airplane frames in the external test.
  The likely reason: the dataset includes fixed-wing military UAVs, which look like small planes.
  The fixed-wing UAV the model missed up close (top middle) may be the flip side: teaching it
  "planes are not drones" probably costs some fixed-wing drone recall. That's my hypothesis; I
  haven't measured it, because the dataset doesn't label drone types.
- **Some "errors" are label problems.** In the bottom middle, the human label box sits below the drone,
  so the model's correct box is scored as a false alarm *and* a miss. In the bottom right, both boxes
  cover the drone, but they overlap less than 50%, so it doesn't count. This is also why mAP50-95
  (67.3%) is much lower than mAP50 (95.8%): the model finds drones, but box tightness varies, partly
  because the labels vary.
- **Turning the threshold up helps false alarms most.** From 0.25 to 0.5, false alarms on drone-free
  photos fall from 4.5% to 2.3%, while recall falls from 92.8% to 87.9% (v3).
- **There's no NMS threshold to tune.** YOLO26 is "NMS-free": it predicts one box per object directly,
  instead of predicting many overlapping boxes and then filtering them with non-maximum suppression.

### Leakage check

Many dataset images are frames from the same videos. If frame 100 is in training and frame 101 is in
the test set, a high score partly measures memory. The evaluation fingerprints every image with a
perceptual hash (dHash) and re-scores on only the test images with no near-copy in training.
9% of test images had a near-copy. Without them, scores barely move: v2 precision is 95.0% and recall
89.9%, against 95.1% and 90.1% on the full set (v3: 95.4% and 92.7%, against 95.5% and 92.8%). So the
results are not inflated by leakage.

### Honest limits

- Daytime, visible-light images only. No night, thermal or radar data.
- Small, distant airplanes, birds and helicopters against open sky still fool it most of the time (75% false alarms on
  the external test). That is too many for real use. This is a demo, not a safety system.

## How it works

1. **Data** ([dronedet/data.py](dronedet/data.py)): downloads the
   [Seraphim Drone Detection Dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset)
   (83,000 images pooled from 23 public datasets) and samples 20,000 training and 2,000 validation images
   with a fixed seed. The official 8,349-image test split is never used for training or tuning.
   [dronedet/negatives.py](dronedet/negatives.py) builds the drone-free sets from COCO.
2. **Training** ([dronedet/train.py](dronedet/train.py)): starts from YOLO26n, a small detector
   pre-trained on COCO (80 everyday object types), and fine-tunes it to detect one class, "drone".
   This is *transfer learning*: the model already knows edges, shapes and textures, so it only has to
   learn what makes a drone a drone. I picked the nano size because it runs in real time on a CPU,
   and YOLO26 because it's faster on CPU than YOLO11 and its training targets small objects.
   **Image size is 640 px** because every image in the dataset is already 640x640, so training at
   1280 would only upscale the same pixels, at about 4x the compute.
3. **Evaluation** ([dronedet/evaluate.py](dronedet/evaluate.py), [dronedet/metrics.py](dronedet/metrics.py)):
   Ultralytics' mAP, plus my own precision and recall at the thresholds the app offers, recall by drone
   size, false alarms on drone-free photos, the leakage check and a gallery of failures.
4. **Export and benchmark** ([dronedet/benchmark.py](dronedet/benchmark.py)): ONNX and Core ML (FP16 and
   INT8) exports, each timed and re-scored.
5. **Live demo** ([web/](web)): a static web page where the model runs *in the visitor's browser* with
   ONNX Runtime Web: WebGPU when the browser has it, otherwise WebAssembly on the CPU. Photos, videos and
   the camera all work, with an FPS counter on video. Nothing is uploaded to a server, and it is free to
   host as a static Hugging Face Space. The model is exported to ONNX with YOLO26's NMS-free head, so the
   page only has to resize the image, run the model and draw the boxes it returns
   ([web/detect.js](web/detect.js), tested with Node).
6. **Python app** ([app.py](app.py), [dronedet/detect.py](dronedet/detect.py)): the same demo as a Gradio
   app for running locally, with server-side video processing.

**Training runs** (Apple M5 Max GPU): v1 trained for 30 epochs in 161 minutes. The process was killed
during epoch 12 and resumed from its last checkpoint with Ultralytics' `resume`, so no progress was lost.
v2 fine-tuned v1 for 6 epochs (34 minutes) on 20,000 drone images plus 1,890 drone-free images, then
early stopping ended it. v3 continued from v2 for 10 more epochs on the same data (56 minutes).
Settings are recorded in [models/](models).

## Run it yourself

```bash
git clone https://github.com/ovbrav/drone-detector && cd drone-detector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python app.py                     # Python demo, at http://127.0.0.1:7860
pip install -r requirements-export.txt && python scripts/build_web.py && python -m http.server -d web 8000   # browser demo
python -m pytest                  # 44 tests, including a 1-epoch training run on fake data
node --test "web/tests_js/*.test.mjs"   # browser-demo helpers

# Reproduce v1 (about 9 GB of data; about 3 hours on an M5 Max)
python -m dronedet.data download
python -m dronedet.data split
python -m dronedet.negatives      # drone-free TEST photos
python -m dronedet.train --epochs 30
python -m dronedet.evaluate

# Reproduce v2
python -m dronedet.negatives --out data/negatives_train --per-category 700 --seed 1 \
    --exclude-manifest data/negatives/manifest.csv
python -m dronedet.data split --out data/subset_v2 --negatives data/negatives_train
python -m dronedet.train --model models/drone-yolo26n.pt --data data/subset_v2/data.yaml \
    --epochs 12 --patience 5 --name drone-v2 --out models/drone-yolo26n-v2.pt
python -m dronedet.evaluate --weights models/drone-yolo26n-v2.pt --data data/subset_v2/data.yaml --out results_v2

# Reproduce v3: v2 trained for 10 more epochs on the same data
python -m dronedet.train --model models/drone-yolo26n-v2.pt --data data/subset_v2/data.yaml \
    --epochs 10 --name drone-v3 --out models/drone-yolo26n-v3.pt
python -m dronedet.evaluate --weights models/drone-yolo26n-v3.pt --data data/subset_v2/data.yaml --out results_v3

# External test set (data/EXTERNAL.md) and v3 scored on it
python scripts/prepare_external.py --raw <unzipped dataset>/Data --out data/external_svanstrom
python scripts/check_external_leakage.py --min-correlation 0.8 \
    --train data/subset_v2/train/images data/subset_v2/val/images data/raw/train/images data/raw/test/images
python scripts/predict_yolo.py --images data/external_svanstrom/images --out results_external/preds/yolo_v3_external.json
python scripts/score_predictions.py --name yolo_v3 --threshold 0.25 \
    --external results_external/preds/yolo_v3_external.json --out results_external/yolo_v3.json

# License-clean RF-DETR Small (separate environment, no Ultralytics; about 6.6 hours on an M5 Max)
python3 -m venv .venv-rfdetr && .venv-rfdetr/bin/pip install -r requirements-rfdetr.txt
.venv-rfdetr/bin/python -m dronedet.rfdetr_data          # v3's data in COCO layout
.venv-rfdetr/bin/python -m dronedet.rfdetr_train --size small --epochs 20 --patience 4
sh scripts/eval_rfdetr.sh models/drone-rfdetr-small.pth small   # all test sets + ONNX, on CPU

# Export + speed benchmark
pip install -r requirements-export.txt
python -m dronedet.benchmark --weights models/drone-yolo26n-v2.pt --out results_v2
```

## Project layout

```
app.py                  web demo (Gradio)
dronedet/data.py        download + deterministic train/val/test split (+ background images)
dronedet/negatives.py   drone-free photo sets from COCO (test and train kept apart)
dronedet/train.py       fine-tuning
dronedet/evaluate.py    scoring, false alarms, leakage check, failure gallery
dronedet/metrics.py     precision / recall / size buckets in plain Python, fully tested
dronedet/dedup.py       perceptual-hash near-duplicate finder
dronedet/benchmark.py   ONNX / Core ML export + speed and accuracy per format
dronedet/detect.py      inference + drawing, shared by the app and evaluation
dronedet/scoring.py     model-agnostic scoring of saved detections (both models)
dronedet/rfdetr_*.py    RF-DETR data conversion, training, inference/ONNX (Apache-2.0, no Ultralytics)
web/                    in-browser demo (ONNX Runtime Web), deployed as a static Space
scripts/                web build, HF deploy, GIF recorders, external test set, scoring, speed
tests/                  pytest suite, runs in CI (GitHub Actions)
```

## Credits and license

- Data: *Seraphim Drone Detection Dataset* by Łukasz Grzybowski / Seraphim Defence Systems (2025),
  CC BY 4.0, built from 23 public datasets under MIT, CC0 and CC BY 4.0 licenses. See the dataset card
  for the full source list.
- Drone-free photos: [COCO 2017](https://cocodataset.org) (annotations CC BY 4.0; images from Flickr
  under their own licenses). Used for training and testing. Only CC BY / CC BY-SA photos appear in
  this repo, credited in [results/examples/negatives/CREDITS.md](results/examples/negatives/CREDITS.md) and
  [results_v2/examples/negatives/CREDITS.md](results_v2/examples/negatives/CREDITS.md).
- Example and gallery images of drones come from the Seraphim dataset's test split (CC BY 4.0); some carry
  the watermarks of their original sources.
- External test set: *Drone detection dataset* by Fredrik Svanström, Cristofer Englund and Fernando
  Alonso-Fernandez, Halmstad University (2020), CC0-1.0. See [data/EXTERNAL.md](data/EXTERNAL.md).
- RF-DETR: [Roboflow RF-DETR](https://github.com/roboflow/rf-detr), Apache-2.0 (Small model and library).
- Model: [Ultralytics YOLO26](https://docs.ultralytics.com/), AGPL-3.0. This project is therefore
  also AGPL-3.0. See [LICENSE](LICENSE).
- Scope: detection only, on public data.
