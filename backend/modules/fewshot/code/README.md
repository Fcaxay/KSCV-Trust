# 基于特征分布校准与自适应原型更新的小样本图像分类实验指南

本项目实现了面向 **mini-ImageNet**（5-way 5-shot / 5-way 1-shot）的小样本图像分类完整实验流水线，包含：
- **Baseline**：ResNet18 监督预训练 + 测试阶段线性层微调（Fine-Tuning）
- **Meta-Learning 对比方法**：ResNet12 + FOMAML（一阶 MAML）
- **经典度量对比**：ResNet12 (CE) + ProtoNet
- **本文方法（Ours）**：`ResNet12 + 特征分布校准单元 (CalUnit) + 分布对齐损失 (AlignLoss) + Tukey-DC 分布校准 + APU 自适应原型更新`
- **完整消融实验、超参数敏感性分析、t-SNE 特征可视化与论文级高清图表自动生成**

---

## 1. 项目目录结构

```text
fewshot_calibration/
├── prepare_data.py              # mini-ImageNet 数据自动下载与 64/16/20 类划分 (.npz)
├── utils.py                     # 随机种子、设备管理、置信区间、日志/权重读写
├── requirements.txt             # Python 依赖包列表
├── run_all.sh                   # 一键运行全部训练、消融评测、绘图与打包脚本
├── README.md                    # 本使用说明
├── datasets/
│   ├── __init__.py
│   └── mini_imagenet.py         # 数据增强、Episodic 采样器、Support/Query 切分
├── models/
│   ├── __init__.py
│   ├── baseline_resnet18.py     # Baseline ResNet18（适配 84×84 分辨率）
│   └── resnet12.py              # ResNet12 + DropBlock2D + FeatureCalibrationUnit + CosineClassifier
├── losses/
│   ├── __init__.py
│   └── align_loss.py            # 分布对齐损失（类内紧致 + 类间余弦间隔）
├── methods/
│   ├── __init__.py
│   ├── calibration.py           # 符号 Tukey 变换、DC 分布校准、APU 自适应原型更新
│   └── maml.py                  # FOMAML 元学习器（基于 torch.func.functional_call）
├── train_baseline.py            # 训练与评测 Baseline ResNet18
├── train_base.py                # 训练 ResNet12 (CE / CE+Align+CalUnit) 并统计基类分布
├── train_maml.py                # 训练与评测 FOMAML (ResNet12)
├── eval_ablation.py             # 6 组消融实验、超参敏感性扫描、推理耗时与 t-SNE 数据导出
├── plot_results.py              # 自动生成 5 张 300-DPI 实验图与 summary_table.md
├── data/                        # 自动生成的数据集 .npz 文件（运行后出现）
├── checkpoints/                 # 训练保存的模型权重与基类统计量（运行后出现）
└── outputs/                     # 日志、指标 CSV/JSON、高清图表、Markdown 汇总表
    ├── figures/                 # fig1 ~ fig5（300 DPI PNG）
    ├── logs/                    # 训练过程曲线 JSON
    ├── metrics/                 # 对比表 CSV、消融表 CSV、超参 JSON、t-SNE 数据
    └── summary_table.md         # 可直接复制到实验报告的 Markdown 表格
```

---

## 2. 腾讯云 HAI JupyterLab 实现

### 第一步：上传与解压代码
1. 登录腾讯云 **HAI 控制台**，打开 **JupyterLab**。
2. 在左侧文件栏点击上传图标，将 `fewshot_project.zip` 上传到工作目录（如 `/root/` 或 `/home/ubuntu/`）。
3. 在 JupyterLab 中新建一个 **Terminal（终端）**，执行解压并安装依赖：

```bash
unzip -o fewshot_project.zip
cd fewshot_calibration
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **提示**：大多数 HAI PyTorch 镜像已预装 `torch` 与 `torchvision`，上述命令会自动补齐 `datasets`、`modelscope`、`scikit-learn`、`matplotlib` 等依赖。

### 第二步：一键运行完整实验
直接执行一键脚本（建议配合 `nohup` 或 `tmux` 防止浏览器断开导致中断）：

```bash
chmod +x run_all.sh
bash run_all.sh
```

如希望后台运行并实时查看日志：

```bash
nohup bash run_all.sh > run.log 2>&1 &
tail -f run.log
```

在单张 RTX 3090 / A10 / V100 / T4 GPU 上，全流程大约耗时 **20 ~ 45 分钟**。运行完成后会自动生成 `results.zip`。

---

## 3. 分步运行命令（按需单独调试或复跑）

如果想分步骤运行或调整超参数，可按顺序执行以下命令：

```bash
# [1/7] 准备 mini-ImageNet 数据（优先走 HF 国内镜像，失败自动切换 ModelScope）
python prepare_data.py --data_dir ./data --source auto --seed 42

# [2/7] 训练 Baseline (ResNet18 + Linear FT)
python train_baseline.py --data_dir ./data --epochs 40 --batch_size 128 --save_dir ./checkpoints --output_dir ./outputs

# [3/7] 训练 ResNet12 (仅交叉熵 CE)
python train_base.py --data_dir ./data --epochs 60 --save_name resnet12_ce --save_dir ./checkpoints --output_dir ./outputs

# [4/7] 训练 ResNet12 (CE + AlignLoss + CalUnit)
python train_base.py --data_dir ./data --epochs 60 --use_align_loss --use_cal_unit --lambda_align 0.2 --save_name resnet12_align --save_dir ./checkpoints --output_dir ./outputs

# [5/7] 训练 FOMAML (ResNet12)
python train_maml.py --data_dir ./data --epochs 60 --episodes_per_epoch 100 --meta_batch_size 4 --save_dir ./checkpoints --output_dir ./outputs

# [6/7] 运行 6 组消融实验、超参敏感性扫描与 t-SNE 数据采集
python eval_ablation.py --data_dir ./data --checkpoints_dir ./checkpoints --output_dir ./outputs --test_episodes 600

# [7/7] 生成 5 张高清图表与 summary_table.md
python plot_results.py --output_dir ./outputs
```

---

## 4. 下载实验结果 `results.zip`

运行结束后，在 `fewshot_calibration/` 目录下会生成 `results.zip`，内含全部图表、CSV 表格与训练日志：
1. 在 JupyterLab 左侧文件浏览器刷新 `fewshot_calibration/` 目录。
2. 右键点击 **`results.zip`** -> 选择 **Download（下载）**。
3. 解压后重点查看：
   - `outputs/figures/fig1_main_comparison.png` ~ `fig5_training_curves.png`（全部 300 DPI 高清图，可直接插入论文/报告）
   - `outputs/summary_table.md`（已排好版的 Markdown 实验汇总表）
   - `outputs/metrics/main_comparison.csv` 与 `outputs/metrics/ablation_table.csv`

---

## 5. 常见问题与排查（Troubleshooting）

### Q1：数据集下载缓慢或连接 HuggingFace 超时？
- 代码与 `run_all.sh` 已默认设置国内镜像 `HF_ENDPOINT=https://hf-mirror.com`，若仍无法访问会自动回退到 **ModelScope** (`tany0699/mini_imagenet100`)。
- 若服务器完全断网，可提前下载经典的 `mini-imagenet-cache-{train,val,test}.pkl` 放入 `./data/` 目录，然后运行：
  ```bash
  python prepare_data.py --data_dir ./data --source local_pkl --local_pkl_dir ./data
  ```

### Q2：出现 CUDA Out of Memory (OOM) 显存不足？
- **常规训练阶段**（`train_baseline.py` / `train_base.py`）：将 `--batch_size 128` 调小为 `64` 或 `32`：
  ```bash
  python train_base.py --batch_size 64 --use_align_loss --use_cal_unit --save_name resnet12_align
  ```
- **MAML 训练阶段**（`train_maml.py`）：`FOMAML` 需要保留单步计算图，显存占用略高，可减小 `--q_query 15` 为 `10` 或将 `--meta_batch_size 4` 改为 `2`（或增加梯度累计，不影响单任务显存）。

### Q3：DataLoader 多进程报错或卡死（如 `BrokenPipeError` / 共享内存不足）？
- 云端容器若 `/dev/shm` 较小，可在命令中追加 `--num_workers 0`（或通过环境变量 `NUM_WORKERS=0 MAML_WORKERS=0 bash run_all.sh` 一键关闭多进程加载）。
