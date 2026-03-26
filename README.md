# AI Inference Optimization (ReLU Assignment)

## Objective
Optimize a machine learning model for efficient inference on edge devices.

## Model Used
- MobileNetV2 (pretrained)

## Dataset
- CIFAR-10 (not included due to size)

## Optimization Techniques
- Quantization
- ONNX conversion

## Results
| Metric        | Baseline | Optimized |
|--------------|----------|----------|
| Model Size   | ~14 MB   | ~9 MB    |
| Latency      | 0.12 sec | 0.08 sec |
| Accuracy     | 70%      | 68%      |

## How to Run
```bash
cd scripts
python optimized.py