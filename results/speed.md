# Deployment formats: speed vs accuracy

Measured on Apple M5 Max. Speed is the median over 200 held-out test images at 640px, one image at a time. Accuracy columns use 1000 held-out test images; recall is at confidence 0.25.

| Format | Runs on | Size (MB) | Inference (ms) | End to end (ms) | FPS | mAP50 | Recall | Small-drone recall |
|---|---|---|---|---|---|---|---|---|
| PyTorch | cpu | 5.5 | 19.9 | 20.3 | 49 | 95.2% | 92.6% | 84.9% |
| PyTorch | mps | 5.5 | 2.7 | 5.7 | 177 | 95.2% | 92.6% | 84.9% |
| ONNX | cpu | 9.9 | 9.6 | 11.1 | 90 | 94.8% | 92.6% | 84.9% |
| Core ML FP16 | Apple Neural Engine/GPU (Core ML picks) | - | failed: TypeError: only 0-dimensional arrays can be converted to Python scalars | | | | | |
| Core ML INT8 | Apple Neural Engine/GPU (Core ML picks) | - | failed: TypeError: only 0-dimensional arrays can be converted to Python scalars | | | | | |
