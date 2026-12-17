# AVOID

**AVOID：会话推荐中被拒绝物品属性的选择性建模**

支持 ReDial 和 INSPIRED 的训练与测试，数据已包含在 `data/` 中。以下命令均在项目根目录执行。

## 1. 安装

以下以 Python 3.10、CUDA 12.4 为例：

```bash
conda create -n avoid python=3.10 -y
conda activate avoid
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 2. 预训练模型

使用 [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5)，运行时自动下载，项目不包含模型权重。

若已下载到本地，在训练或测试命令后添加 `--base-model /path/to/bge-base-en-v1.5 --local-files-only`。

## 3. 训练

ReDial：

```bash
CUDA_VISIBLE_DEVICES=0 bash run_redial.sh \
  --data-dir data/redial_feedback \
  --output-dir outputs/redial_seed2024 \
  --seed 2024
```

INSPIRED：

```bash
CUDA_VISIBLE_DEVICES=0 bash run_inspired.sh \
  --data-dir data/inspired_feedback \
  --output-dir outputs/inspired_seed2024 \
  --seed 2024
```

默认使用单张 GPU 和 BF16；不支持 BF16 时添加 `--no-bf16`。每次训练请使用新的输出目录。

训练按验证集 NDCG@10 选择最佳模型，并自动测试。输出目录中的 `best/` 保存模型，`test_results.json` 保存 Recall、NDCG、DH、DS 的 @10/50 指标及 Top-50 推荐列表。

## 4. 单独测试

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint outputs/redial_seed2024/best \
  --data-dir data/redial_feedback \
  --output outputs/redial_seed2024/test_recheck.json
```

测试 INSPIRED 时，将上述路径中的 `redial` 替换为 `inspired`。输出文件须使用新文件名。使用 CPU 时添加 `--device cpu --no-bf16`。

更多参数见 `python train.py --help` 和 `python evaluate.py --help`。
