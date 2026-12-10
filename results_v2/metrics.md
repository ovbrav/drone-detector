# Evaluation results

Model `models/drone-yolo26n-v2.pt` on 8349 held-out test images (8627 labeled drones). Image size 640.

## Headline (confidence 0.25, the app's default)

| Metric | Value | Plain English |
|---|---|---|
| Precision | 95.1% | Of the boxes it draws, this share are real drones |
| Recall | 90.1% | Of the real drones, this share get found |
| mAP50 | 94.7% | Benchmark score averaged over all thresholds |
| mAP50-95 | 63.6% | Same, but also rewards tight boxes |
| CPU speed | 20 ms/image | One image on a laptop-class CPU |

## Precision vs recall at each threshold

| Threshold | Precision | Recall | F1 | False boxes | Missed drones |
|---|---|---|---|---|---|
| 0.1 | 89.3% | 93.0% | 91.1% | 962 | 605 |
| 0.25 | 95.1% | 90.1% | 92.5% | 402 | 851 |
| 0.4 | 97.0% | 86.1% | 91.2% | 233 | 1197 |
| 0.5 | 97.7% | 82.3% | 89.4% | 164 | 1526 |
| 0.6 | 98.6% | 76.2% | 86.0% | 92 | 2050 |
| 0.75 | 99.6% | 53.5% | 69.6% | 19 | 4011 |

## Recall by drone size (confidence 0.25)

| Size | Drones | Recall |
|---|---|---|
| Small (under 32x32 px) | 2051 | 89.9% |
| Medium | 2741 | 88.4% |
| Large (over 96x96 px) | 3835 | 91.5% |

## Leakage check

766 of 8349 test images (9.2%) look almost identical to a training image (dHash distance <= 4). On the 7583 test images with no near-copy in training: precision 95.0%, recall 89.9%.

## False alarms on drone-free photos (birds, planes, kites)

1050 COCO photos with no drone. False-alarm rate = share of photos where the model drew at least one box.

| Threshold | False-alarm rate |
|---|---|
| 0.1 | 27.8% |
| 0.25 | 18.8% |
| 0.4 | 12.3% |
| 0.5 | 8.9% |
| 0.6 | 4.9% |
| 0.75 | 1.3% |

| Category (at 0.25) | Photos | False-alarm rate |
|---|---|---|
| airplane | 350 | 30.6% |
| bird | 350 | 15.4% |
| kite | 350 | 10.3% |
