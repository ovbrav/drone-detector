# Deployment formats: speed vs accuracy

Measured on Apple M5 Max. Speed is the median over 200 held-out test images at 640px, one image at a time. Accuracy columns use 1000 held-out test images; recall is at confidence 0.25.

| Format | Runs on | Size (MB) | Inference (ms) | End to end (ms) | FPS | mAP50 | Recall | Small-drone recall |
|---|---|---|---|---|---|---|---|---|
| PyTorch | cpu | 5.5 | 19.2 | 19.7 | 51 | 95.2% | 92.6% | 84.9% |
| PyTorch | mps | 5.5 | 2.6 | 5.5 | 181 | 95.2% | 92.6% | 84.9% |
| ONNX | cpu | 9.9 | 10.6 | 11.2 | 89 | 94.8% | 92.6% | 84.9% |
| Core ML FP16 | Apple Neural Engine/GPU (Core ML picks) | 5.0 | 4.6 | 5.0 | 201 | 94.7% | 92.7% | 84.9% |
| Core ML INT8 | Apple Neural Engine/GPU (Core ML picks) | 2.7 | 4.4 | 4.8 | 211 | 94.6% | 92.8% | 84.9% |
