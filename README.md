# Drone Detector

A computer-vision model that finds drones in photos and video, with a web demo anyone can try.
I fine-tuned a YOLO26 object detector on a public dataset of labeled drone images, trained it on my
own Mac Studio, measured it on 8,349 images it never saw, found that it mistook planes and birds for
drones, and retrained it to fix that.

**[Live demo](https://huggingface.co/spaces/ovbrav/drone-detector)** (runs in your browser) · [Full results](results_v3/metrics.md) · [How it works](#how-it-works) · [What went wrong](#failure-analysis)

![Demo: uploading images and getting drone boxes back](docs/demo.gif)

## Results at a glance

| | v1: drones only | v2: + drone-free photos | **v3: v2 trained longer (shipped)** |
|---|---|---|---|
| Precision on drone test set (boxes that are real drones) | 95.5% | 95.1% | 95.5% |
| Recall on drone test set (drones it finds) | 93.5% | 90.1% | 92.8% |
| Recall for small drones (under 32x32 px) | 92.2% | 89.9% | 91.7% |
| mAP50 / mAP50-95 | 96.0% / 67.5% | 94.7% / 63.6% | 95.8% / 67.3% |
| **False alarms on 1,050 drone-free photos** (birds, planes, kites) | **68.7%** | **18.8%** | **4.5%** |
| False alarms at confidence 0.5 | 47.1% | 8.9% | 2.3% |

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

## Failure analysis

![Examples of misses and false alarms](docs/failures.jpg)

Green boxes are the human labels; red boxes are the model's. I looked through random samples of
each kind of error ([v2 examples](results_v2/examples), [v3 examples](results_v3/examples)). Airliner photo: COCO 2017 / Flickr, CC BY-SA 2.0
([credits](results_v2/examples/negatives/CREDITS.md)); the rest are from the Seraphim dataset (CC BY 4.0).

- **Tiny drones get missed.** A drone a few pixels wide over a busy background is the hardest case. Recall
  drops from 91.5% for large drones to 89.9% for small ones.
- **Airliners seen from below are the worst false alarm** (31% of airplane photos still trigger it).
  That makes sense: the dataset includes fixed-wing military UAVs, which look like small planes.
  The fixed-wing UAV the model missed up close (top middle) may be the flip side: teaching it
  "planes are not drones" probably costs some fixed-wing drone recall. That's my hypothesis; I
  haven't measured it, because the dataset doesn't label drone types.
- **Some "errors" are label problems.** In the bottom middle, the human label box sits below the drone,
  so the model's correct box is scored as a false alarm *and* a miss. In the bottom right, both boxes
  cover the drone, but they overlap less than 50%, so it doesn't count. This is also why mAP50-95
  (67.5%) is much lower than mAP50 (96.0%): the model finds drones, but box tightness varies, partly
  because the labels vary.
- **Turning the threshold up helps false alarms most.** From 0.25 to 0.5, false alarms on drone-free
  photos fall from 18.8% to 8.9%, while recall falls from 90.1% to 82.3%.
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
- The false-alarm test covers birds, planes and kites, not every possible look-alike.
- 19% false alarms at the default setting is still too many for real use. This is a demo, not a safety system.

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
python scripts/build_web.py && python -m http.server -d web 8000   # browser demo, needs requirements-export.txt
python -m pytest                  # 39 tests, including a 1-epoch training run on fake data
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
web/                    in-browser demo (ONNX Runtime Web), deployed as a static Space
scripts/                web build, Hugging Face deploy, demo GIF recorders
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
- Model: [Ultralytics YOLO26](https://docs.ultralytics.com/), AGPL-3.0. This project is therefore
  also AGPL-3.0. See [LICENSE](LICENSE).
- Scope: detection only, on public data.
