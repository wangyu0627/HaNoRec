# HaNoRec 中文运行说明

## 安装与离线自检

克隆或解压后进入含 `main_mllm.py` 的仓库根目录。建议单独创建 Python 3.11 环境。训练 GPU 版本时，先安装匹配 CUDA 环境的 PyTorch 2.7.1 和 torchvision 0.22.1。

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py --work-dir smoke-demo
```

看到 `Smoke test passed` 表示微型模型已跑完数据准备、SFT、DPO、权重重载和预测。使用 `--work-dir` 时请指定新目录。上述命令会在 `smoke-demo` 中保留微型模型、图片、数据、SFT 和 DPO 适配器以及预测。要验证重新加载，可接着运行下面的命令。

```bash
python main_mllm.py --repo-root smoke-demo --model smoke-demo/tiny-model --hit 3 --training-mode dpo --do-predict
```

## 切换到正式数据

从 [README](README.md) 中的数据链接获取数据。将标题 CSV、三个 TSV 和 `images` 目录放到 `data/microlens/` 或 `data/movielens/`。将命令里的模型路径换成本地 Qwen2.5-VL 权重目录。

```bash
python scripts/prepare_data.py --dataset microlens
python main_mllm.py --dataset microlens --hit 3 --model /models/Qwen2.5-VL-3B-Instruct --do-train --do-predict
```

| 目标 | 入口或选项 |
|---|---|
| 多模态 | `main_mllm.py` |
| 纯文本 | `main_llm.py`，同时指定纯文本 Qwen2.5 权重 |
| 二分类 AUC | `--hit 1` |
| 排名 HR@3、NDCG@3 | `--hit 3` |
| 依次训练两个阶段 | `--training-mode both`，默认选项 |
| 仅使用已有 SFT 训练 DPO | `--training-mode dpo --do-train` |
| 复用训练结果，仅评测 | `--training-mode dpo --do-predict` |
| 查看参数和路径 | `--dry-run` |
| 另起一轮训练，保留旧目录 | `--run-dir 新目录` |

正式验证与预测默认覆盖整个分区。每轮训练选择验证集最佳权重。预测写入 `checkpoints/<数据集>/<模式>_hit<任务>/results/` 的独立子目录，含 `predictions.jsonl` 和 `metrics.json`。训练途中若已有同名阶段目录，指定新运行目录，避免覆盖旧模型。

## Netflix

公开文件缺真实时间顺序。提供表头为 `user,item,timestamp` 的 CSV 或 TSV，物品 ID 需要与标题表一致。同一用户同一时间的多条事件需先提供更精确的顺序。通过时间校验后按用户划分 8:1:1，训练和复评均需传入同一份 `--interactions` 文件。

```bash
python scripts/prepare_data.py --dataset netflix --interactions data/netflix/events.csv
```

## 常见问题

- 提示缓存过期时，先确认源数据和参数是否正确。数据命令可用 `--force`，训练入口可用 `--force-prepare`，只重建派生文件。
- 显存不足时可降低 `--image-max-pixels`。DPO 的全局微批次至少要有三对样本，梯度累积不参与这个计数。为避免 NoDO 反向重算丢失噪声，当前训练关闭梯度检查点。
- 小样本验证集如果只有一个类别，AUC 无法定义。使用同时含有正负标签的验证集。
- 旧仓库的 SFT、DPO 适配器缺少任务与权重校验信息。新版默认按新数据重新训练两阶段，防止误加载。
