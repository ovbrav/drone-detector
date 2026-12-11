# Evaluation results

Model `models/drone-yolo26n-v3.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 95.5% | Of the boxes it draws, this share are real drones |
| Recall | 92.8% | Of the real drones, this share get found |
| mAP50 | 95.8% | Benchmark score averaged over all thresholds |
| mAP50-95 | 67.3% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 91.4% | 94.3% | 92.8% | 770 | 488 |
| 0.25 | 95.5% | 92.8% | 94.1% | 377 | 620 |
| 0.4 | 97.0% | 90.3% | 93.5% | 237 | 837 |
| 0.5 | 97.7% | 87.9% | 92.5% | 180 | 1047 |
| 0.6 | 98.4% | 83.5% | 90.3% | 118 | 1426 |
| 0.75 | 99.5% | 66.5% | 79.7% | 31 | 2887 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 91.7% |
| Medium | 2741 | 92.0% |
| Large (over 96x96 px) | 3835 | 94.0% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 95.4%, recall 92.7%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 8.2% |
| 0.25 | 4.5% |
| 0.4 | 2.9% |
| 0.5 | 2.3% |
| 0.6 | 1.7% |
| 0.75 | 0.6% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 4.3% |
| bird | 350 | 7.7% |
| kite | 350 | 1.4% |
