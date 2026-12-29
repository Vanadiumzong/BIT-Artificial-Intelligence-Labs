"""基础17 预训练 BERT 微调（bert-base-uncased，AG News 4 类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（bert_classifier.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现 BertClassifier 与 tokenization / 训练 / 评估全过程，微调 bert-base-uncased 完成 AG News 4 分类。

输入 / 输出（形状与 dtype）：
  input_ids:[B,128] int64；attention_mask:[B,128] int64（1=真实 token, 0=padding）；取 BERT pooler_output [B,768] -> Dropout(0.3) -> Linear(768,4)；输出 logits:[B,4] float32。

必须保留的顶层符号：
  BertClassifier（BERT + Dropout + Linear 分类头（**含 TODO S1/S2**））; AGNewsDataset（AG News 数据集（**含 TODO S3** tokenization））; set_seed / count_parameters / evaluate（种子 / 参数 / 评估（已提供））; main（argparse 入口（**含 TODO S4** 微调训练步骤））
关键属性：BertClassifier: bert, dropout, classifier

TODO 清单：
  - TODO S1 @ BertClassifier.__init__：构建 bert + Dropout(0.3) + Linear(768,4)
  - TODO S2 @ BertClassifier.forward：取 pooler_output -> Dropout -> 分类头（返回 [B,4] logits）
  - TODO S3 @ AGNewsDataset.__getitem__：tokenization：ids/mask [128] int64 + label
  - TODO S4 @ main 训练循环：微调训练五步（清梯度 / 前向 / 损失 / 反向 / 更新）

依赖：torch, transformers, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/AGNews/train.csv`、`test.csv` 内置；**首次运行需联网下载 bert-base-uncased 预训练权重（约 440MB）与词表**（或预先放入 HuggingFace 缓存 / 设 HF_ENDPOINT 镜像）；`check_submission.py` **不下载**任何权重。
CLI 参数：--max-train-samples --test-size --seed --epochs --batch-size --lr --max-len --device
"""

from __future__ import annotations

import torch.nn as nn
from transformers import BertModel
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
import dataset

# S1 训练优先使用本地预训练目录，可通过环境变量指定。
MODEL_NAME = os.environ.get("B17_MODEL_DIR", "bert-base-uncased")

NUM_CLASSES = 4

class BertClassifier(nn.Module):
    def __init__(self, config=None):  # S1
        super().__init__()
        # TODO S1: 构建 BertClassifier（预训练 BERT + Dropout 分类头）
        #   输入: MODEL_NAME="bert-base-uncased"（12 层/12 头/768 维）; NUM_CLASSES=4
        #   任务: self.bert = BertModel.from_pretrained(MODEL_NAME)   # 首次运行联网下载约 440MB 权重
        #         self.dropout = nn.Dropout(0.3)
        #         self.classifier = nn.Linear(self.bert.config.hidden_size, NUM_CLASSES)  # 768 -> 4
        #   必须得到: self.bert / self.dropout / self.classifier（属性名固定，strict 加载）
        #   边界: 分类层输入维度用 self.bert.config.hidden_size（=768），不要写死其它值
        # S1 正常微调读取预训练参数；离线复测时可从配置建模并严格加载完整权重。
        self.bert = BertModel.from_pretrained(MODEL_NAME) if config is None else BertModel(config)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, NUM_CLASSES)

    def forward(self, input_ids, attention_mask):
        # TODO S2: BERT 前向 + 池化头（取 [CLS] pooler_output）
        #   输入: input_ids:[B,128] int64（token id）; attention_mask:[B,128] int64（1=真实,0=padding）
        #   任务: outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        #         cls_output = outputs.pooler_output          # [B,768]，[CLS] 池化向量
        #         x = self.dropout(cls_output)                # [B,768]
        #         logits = self.classifier(x)                 # [B,4]
        #         return logits
        #   必须得到: 返回 [B, 4] float32 logits（不加 Softmax）
        #   边界: 用 pooler_output（而非 last_hidden_state）；ids/mask 均为 int64
        # S2 使用池化后的 CLS 表示，直接返回四个类别的 logits。
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(outputs.pooler_output))

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

MODEL_PATH = RESULT_DIR / "bert_classifier.pth"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 2

DEFAULT_BATCH_SIZE = 16

DEFAULT_LR = 2e-5

MAX_LEN = 128

def set_seed(seed: int = DEFAULT_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class AGNewsDataset(Dataset):
    """AG News 文本分类数据集（与题目材料 Reference_code.py 一致）。

    Tokenizer 编码输出 input_ids 与 attention_mask，padding 到 MAX_LEN。
    """

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        # TODO S3: 单条样本的 tokenization（ids / attention_mask）
        #   输入: index:int; self.texts[index]:str; self.labels[index]:int; self.tokenizer:BertTokenizer
        #   任务: text = self.texts[index]; label = self.labels[index]
        #         encoding = self.tokenizer(text, padding="max_length", truncation=True,
        #                                   max_length=MAX_LEN, return_tensors="pt")
        #         返回 dict{ "input_ids": encoding["input_ids"].squeeze(0),        # [128] int64
        #                    "attention_mask": encoding["attention_mask"].squeeze(0),  # [128] int64
        #                    "label": torch.tensor(label, dtype=torch.long) }
        #   必须得到: ids/mask 形状 [MAX_LEN]=[128] int64；label 标量 int64
        #   边界: padding/truncation 到 MAX_LEN；DataLoader 再批为 [B,128]
        # S3 按长度 128 截断或补齐，注意力掩码标出真实词元。
        enc = self.tokenizer(self.texts[index], padding="max_length", truncation=True,
                             max_length=MAX_LEN, return_tensors="pt")
        return {"input_ids": enc["input_ids"].squeeze(0).long(),
                "attention_mask": enc["attention_mask"].squeeze(0).long(),
                "label": torch.tensor(self.labels[index], dtype=torch.long)}

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (测试准确率 %, 单样本推理时延 ms)。"""
    model.eval()
    correct = 0
    total = 0
    start = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        output = model(input_ids, mask)
        pred = torch.argmax(output, dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total

def main():
    ap = argparse.ArgumentParser(description="预训练 BERT 微调基准评测")
    ap.add_argument("--max-train-samples", type=int, default=dataset.DEFAULT_TRAIN_SIZE,
                    help="训练集抽样条数（0 表示除验证集外的所有样本）")
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: max_train_samples={args.max_train_samples} "
          f"test={args.test_size} seed={args.seed} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.lr} max_len={args.max_len}")
    print(f"使用设备: {device}")

    # 1) 数据
    # S5 随包 test.csv 与训练集重叠。仅从 train.csv 随机划分，按编码去重。
    import pandas as pd
    if args.max_len != MAX_LEN:
        ap.error("本实验固定使用 128 个位置")
    df = pd.read_csv(Path(dataset.__file__).resolve().parent / "data/AGNews/train.csv")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.vocab_size != 30522:
        raise ValueError("请使用 bert-base-uncased 的原始词表")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(df))
    n = args.max_train_samples or len(df) - args.test_size
    if n < 1 or args.test_size < 1 or n + args.test_size > len(df):
        ap.error("请留出足够的验证样本")
    def subset(idx):
        part = df.iloc[idx]
        return {"texts": part.text.tolist(), "labels": part.label.to_numpy(dtype=np.int64)}
    train = subset(order[:n])
    seen = set()
    for start in range(0, n, 512):
        ids = tokenizer(train["texts"][start:start+512], truncation=True, max_length=MAX_LEN)["input_ids"]
        seen.update(map(tuple, ids))
    hold = []
    for idx in order[n:]:
        key = tuple(tokenizer(df.text.iloc[idx], truncation=True, max_length=MAX_LEN)["input_ids"])
        if key not in seen:
            seen.add(key)
            hold.append(idx)
            if len(hold) == args.test_size:
                break
    test = subset(hold)
    print("微调与留出验证条数",len(train["texts"]),len(hold))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(RESULT_DIR / "split.npz", train=order[:n], validation=hold)

    train_dataset = AGNewsDataset(train["texts"], train["labels"], tokenizer)
    test_dataset = AGNewsDataset(test["texts"], test["labels"], tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 3) 模型（首次运行自动下载约 440MB 预训练权重）
    print(f"[model] 加载预训练 BERT: {MODEL_NAME} ...")
    model = BertClassifier().to(device)
    params = count_parameters(model)
    print(f"[model] 参数量: {params:,}")

    # S4 使用 AdamW 更新全部参数。
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    loss_history = []
    acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):  # S4
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            # TODO S4: 单个 batch 的微调训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:BertClassifier; input_ids:[B,128] int64; mask:[B,128] int64; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.AdamW
            #   任务: optimizer.zero_grad() -> output = model(input_ids, mask) ->
            #         loss = criterion(output, labels) -> loss.backward() -> optimizer.step()
            #   必须得到: loss:标量（下面 total_loss += loss.item() * labels.size(0) 使用）
            #   边界: 五步缺一不可；output 为 [B,4] logits
            # S4 全参数微调。支持 BF16 的显卡使用混合精度，权重仍保存为 FP32。
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                output = model(input_ids, mask)
                loss = criterion(output, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 100 == 0:
                print(f"Epoch {epoch} batch {step}/{len(train_loader)} loss={loss.item():.4f}", flush=True)
            total_loss += loss.item() * labels.size(0)

        avg_loss = total_loss / len(train_dataset)
        test_acc, _ = evaluate(model, test_loader, device)
        loss_history.append(avg_loss)
        acc_history.append(test_acc)
        print(f"Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  "
              f"ValidationAcc={test_acc:.2f}%")

    # 4) 保存模型
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[test] 模型已保存: {MODEL_PATH}")

    # 5) 指标
    test_acc, ms = evaluate(model, test_loader, device)
    results = {
        "evaluation": "train.csv 留出验证",  # S5
        "model": "BertClassifier (bert-base-uncased)",
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "max_len": args.max_len,
        "test_accuracy": test_acc,
        "parameters": params,
        "ms_per_sample": ms,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }

    json_path = RESULT_DIR / "bert_finetune_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "bert_finetune_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["test_accuracy", test_acc])
        w.writerow(["parameters", params])
        w.writerow(["ms_per_sample", ms])
        for e, (l, a) in enumerate(zip(loss_history, acc_history), start=1):
            w.writerow([f"epoch_{e}_loss", l])
            w.writerow([f"epoch_{e}_test_acc", a])

    # 6) 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("BERT Fine-tuning Loss (AG News)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 7) 可读报告
    print("\n" + "=" * 60)
    print("预训练 BERT 微调基准评测报告（Benchmark Results）")
    print("=" * 60)
    print(f"模型结构  : BertModel(bert-base-uncased) + Dropout(0.3) + Linear(768, 4)")
    print(f"测试准确率: {test_acc:.2f}%   （达标≥90%，优秀≥93%）")
    print(f"参数量    : {params:,}  （BERT-base 约 1.1 亿）")
    print(f"推理时延  : {ms:.4f} ms/样本")
    print(f"模型文件  : {MODEL_PATH}")
    print(f"结果已保存: {json_path}  /  {csv_path}")
    print("提示: 首次运行需联网下载预训练权重；若下载极慢，可设置环境变量 "
          "HF_ENDPOINT=https://hf-mirror.com 后重试。")

if __name__ == "__main__":
    main()
