# Evaluation results

Model `models/drone-yolo26n.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 95.5% | Of the boxes it draws, this share are real drones |
| Recall | 93.5% | Of the real drones, this share get found |
| mAP50 | 96.0% | Benchmark score averaged over all thresholds |
| mAP50-95 | 67.5% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 91.1% | 95.0% | 93.0% | 802 | 434 |
| 0.25 | 95.5% | 93.5% | 94.5% | 382 | 561 |
| 0.4 | 97.1% | 91.1% | 94.0% | 236 | 764 |
| 0.5 | 97.8% | 88.6% | 92.9% | 174 | 987 |
| 0.6 | 98.3% | 84.3% | 90.8% | 126 | 1351 |
| 0.75 | 99.3% | 67.9% | 80.7% | 43 | 2767 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 92.2% |
| Medium | 2741 | 92.5% |
| Large (over 96x96 px) | 3835 | 95.0% |

## Leakage check

756 of 8349 test images (9.0%) look almost identical to a training image (dHash distance <= 4). On the 7593 test images with no near-copy in training: precision 95.4%, recall 93.4%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 84.0% |
| 0.25 | 68.7% |
| 0.4 | 54.8% |
| 0.5 | 47.1% |
| 0.6 | 37.8% |
| 0.75 | 21.1% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 80.0% |
| bird | 350 | 64.6% |
| kite | 350 | 61.4% |
