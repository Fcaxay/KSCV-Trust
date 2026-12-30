# Few-Shot Classification Experiment Summary (mini-ImageNet)

## 1. Main Comparison

| Method | Backbone | 5-way 5-shot (%) | 5-way 1-shot (%) | Params (M) | Latency (ms/ep) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline (ResNet18 FT) | ResNet18 | 75.58 ± 0.74 | - | 11.20 | 85.61 |
| MAML (ResNet12 FOMAML) | ResNet12 | 38.50 ± 0.67 | - | 12.47 | 160.36 |
| ResNet12 (CE) + ProtoNet | ResNet12 | 75.80 ± 0.73 | 59.23 ± 0.90 | 12.46 | 43.38 |
| Ours (CE+Align + DC + APU) | ResNet12+CalUnit | 75.98 ± 0.78 | 63.91 ± 1.16 | 12.47 | 47.19 |

## 2. Ablation Study

| Configuration | Backbone | 5-way 5-shot (%) | 5-way 1-shot (%) | Params (M) | Latency (ms/ep) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ResNet12 (CE) + ProtoNet | ResNet12 | 75.80 ± 0.73 | 59.23 ± 0.90 | 12.46 | 43.38 |
| ResNet12 (CE+Align) + ProtoNet | ResNet12+CalUnit | 74.61 ± 0.73 | 59.04 ± 0.90 | 12.47 | 43.39 |
| ResNet12 (CE+Align) + Tukey+L2 | ResNet12+CalUnit | 74.70 ± 0.72 | 59.43 ± 0.90 | 12.47 | 43.46 |
| ResNet12 (CE+Align) + DC | ResNet12+CalUnit | 73.20 ± 0.77 | 58.11 ± 0.99 | 12.47 | 44.87 |
| ResNet12 (CE+Align) + APU | ResNet12+CalUnit | 76.56 ± 0.76 | 65.57 ± 1.08 | 12.47 | 45.39 |
| Ours (CE+Align + DC + APU) | ResNet12+CalUnit | 75.98 ± 0.78 | 63.91 ± 1.16 | 12.47 | 47.19 |

## 3. Hyperparameter Sensitivity (300 episodes)

### Top-k Nearest Base Classes (APU iters = 3)

| Top-k | 5-way 5-shot (%) | 5-way 1-shot (%) |
| :---: | :---: | :---: |
| 1 | 76.68 ± 1.07 | 63.86 ± 1.68 |
| 2 | 76.16 ± 1.11 | 63.74 ± 1.68 |
| 3 | 76.27 ± 1.10 | 63.92 ± 1.67 |
| 5 | 76.20 ± 1.09 | 63.54 ± 1.70 |

### APU Iterations (Top-k = 2)

| APU Iters | 5-way 5-shot (%) | 5-way 1-shot (%) |
| :---: | :---: | :---: |
| 0 | 73.51 ± 1.05 | 57.74 ± 1.46 |
| 1 | 74.88 ± 1.08 | 60.99 ± 1.58 |
| 2 | 75.76 ± 1.09 | 62.65 ± 1.65 |
| 3 | 76.16 ± 1.11 | 63.74 ± 1.68 |
| 5 | 76.73 ± 1.12 | 64.72 ± 1.75 |
