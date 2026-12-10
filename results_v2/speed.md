# Deployment formats: speed vs accuracy

Measured on Apple M5 Max. Speed is the median over 200 held-out test images at 640px, one image at a time. Accuracy columns use 1000 held-out test images; recall is at confidence 0.25.

| Format | Runs on | Size (MB) | Inference (ms) | End to end (ms) | FPS | mAP50 | Recall | Small-drone recall |
|---|---|---|---|---|---|---|---|---|
| PyTorch | cpu | 5.5 | 19.2 | 19.6 | 51 | 93.3% | 88.0% | 83.7% |
| PyTorch | mps | 5.5 | 2.6 | 5.5 | 181 | 93.3% | 88.0% | 83.7% |
| ONNX | cpu | 9.9 | 9.5 | 13.0 | 77 | 92.7% | 88.0% | 83.7% |
| Core ML FP16 | Apple Neural Engine/GPU (Core ML picks) | 5.0 | 4.3 | 4.7 | 212 | 92.6% | 88.0% | 83.7% |
| Core ML INT8 | Apple Neural Engine/GPU (Core ML picks) | 2.7 | 4.1 | 4.5 | 222 | 92.5% | 87.7% | 83.7% |
