# 复现说明

## 1. 默认工作台

环境：Windows / Linux / macOS，Python 3.10+。

```powershell
cd KSCV-Trust
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py --open
```

默认模式只需要 `numpy`。知识图谱问答、自动驾驶故障诊断、医疗混合诊断为实时计算；小样本与低资源 RAG 读取结果文件。

如果 8000 端口被占用：

```powershell
python app.py --port 8001
```

## 2. 冒烟测试

```powershell
python -m unittest discover -s tests -v
```

测试覆盖：图谱 q29 混合搜索、医疗发热+咳嗽、故障诊断、小样本主对比长度、RAG q0006 证据与答案。

## 3. 图谱多跳问答

```powershell
cd backend/modules/kg_search
pip install -r requirements.txt
python src/evaluate.py
python src/demo.py --q q29 --algo hybrid --explain
```

数据和结果在 `data/`、`experiments/`。完整实验约数秒。

## 4. 医疗混合诊断

```powershell
cd backend/modules/medical
python run_all.py
```

核心算法只依赖标准库；`experiment.py` 绘图需要 numpy 与 matplotlib，见模块 `requirements.txt`。

## 5. 小样本图像分类

```powershell
cd backend/modules/fewshot/code
pip install -r requirements.txt
python prepare_data.py --data_dir ./data --source auto
python train_base.py --data_dir ./data --epochs 60 --use_align_loss --use_cal_unit --lambda_align 0.2 --save_name resnet12_align
python eval_ablation.py --data_dir ./data --checkpoints_dir ./checkpoints --output_dir ./outputs --test_episodes 600
```

需要 PyTorch、torchvision 与 mini-ImageNet。仓库不包含原始图像，只保留代码与实验结果；完整流程见 `backend/modules/fewshot/code/README.md`。

## 6. 低资源 RAG

```powershell
cd backend/modules/lowresource
pip install -r requirements.txt
# 需要本地 Ollama，并准备 bge-m3 与 aya-expanse:8b
python src/prepare_belebele.py
python src/retrieve_bge_m3.py
python src/run_llm_test.py
```

数据与结果都已保存在模块目录中；如果只想复现论文数字，直接读取 `results/` 和 `data/processed/` 即可。模型名称与运行参数见模块 `README.md`。

## 7. 演示视频

演示视频位于 `docs/demo/KSCV-Trust_系统演示.mp4`，配音讲稿见 `docs/DEMO_SCRIPT.md`。
