"""基础15 数据增强对比（LeNet，基线 vs RandomAffine） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（lenet.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现 LeNet 与数据增强流水线（RandomAffine + ToTensor + Normalize），控制变量对比基线 / 增强模型。

输入 / 输出（形状与 dtype）：
  训练图像 [N,1,28,28] float32∈[0,1]，经 (x-MEAN)/STD 与训练集随机增强；测试集仅标准化（无随机增强）；输出 logits:[B,10] float32（两模型结构相同）。

必须保留的顶层符号：
  LeNet（经典 LeNet（features/classifier，已提供））; build_tensors / make_test_transform（张量构造 / 测试集预处理（无随机增强，已提供））; make_augment_transform（训练集增强流水线（**含 TODO S1**））; train_one（统一训练函数（**含 TODO S2**））; evaluate / count_parameters / main（公平评测 / 参数 / 入口（已提供））
关键属性：LeNet: features, classifier

TODO 清单：
  - TODO S1 @ make_augment_transform：RandomAffine(±10°, ±0.1, 0.90~1.10) + ToTensor + Normalize
  - TODO S2 @ train_one 单 batch：训练五步（基线/增强共用，仅 train_loader 不同）

依赖：torch, torchvision, Pillow, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/train.npz`、`test.npz`（或 `data/openml` 缓存）内置，断网可跑。
CLI 参数：--train-size --test-size --seed --epochs --batch-size --lr --device
"""

from __future__ import annotations

import torch.nn as nn
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
import dataset

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 10

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

MEAN, STD = 0.1307, 0.3081  # MNIST 全局均值/标准差（与题目材料一致）

NUM_CLASSES = 10

def build_tensors(data: dict):
    """基准数据 -> Tensor（[N,1,28,28] float32 与 [N] int64）。"""
    x = torch.from_numpy(np.ascontiguousarray(data["images"], dtype=np.float32))
    y = torch.from_numpy(data["labels"].astype(np.int64))
    return x, y

def make_augment_transform():
    """训练集增强流水线：RandomAffine + ToTensor + Normalize（仅增强模型使用）。"""
    # TODO S1: 训练集数据增强流水线（RandomAffine + ToTensor + Normalize）
    #   输入: 无（训练集 PIL 灰度图 28x28）; MEAN=0.1307, STD=0.3081
    #   任务: 返回 transforms.Compose([
    #             transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.90, 1.10)),
    #             transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    #   必须得到: 可调用 transform（PIL 图 -> 归一化张量）
    #   边界: 仅训练集使用随机增强；测试集用 make_test_transform（无随机增强）保证控制变量
    # S1 先在 PIL 灰度图上做随机仿射变换，再转张量并标准化。
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.90, 1.10)),
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])

def make_test_transform():
    """测试集预处理：仅 ToTensor + Normalize，不使用任何随机增强。"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEAN,), (STD,)),
    ])

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (总体准确率%, 各类别准确率 dict, 混淆矩阵 ndarray, 单样本时延 ms)。"""
    model.eval()
    correct = 0
    total = 0
    class_correct = np.zeros(NUM_CLASSES, dtype=np.int64)
    class_total = np.zeros(NUM_CLASSES, dtype=np.int64)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        labels_cpu = labels.cpu().numpy()
        preds_cpu = preds.cpu().numpy()
        for t, p in zip(labels_cpu, preds_cpu):
            class_total[t] += 1
            if t == p:
                class_correct[t] += 1
            cm[t, p] += 1
    elapsed = time.perf_counter() - start

    overall = 100.0 * correct / total
    class_acc = {i: (100.0 * class_correct[i] / class_total[i] if class_total[i] else 0.0)
                 for i in range(NUM_CLASSES)}
    return overall, class_acc, cm, elapsed * 1000.0 / total

def train_one(name: str, model: nn.Module, train_loader: DataLoader,
              device: torch.device, epochs: int, lr: float):
    """统一训练协议（与基线/增强模型完全一致，仅数据不同）。"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # TODO S2: 单个 batch 的训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:LeNet; images:[B,1,28,28] float32（已标准化）; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam
            #   任务: optimizer.zero_grad() -> outputs = model(images) -> loss = criterion(outputs, labels) ->
            #         loss.backward() -> optimizer.step()
            #   必须得到: loss:标量（下面 total_loss 累加）; outputs:[B,10]（下面 argmax 统计 correct）
            #   边界: 基线/增强两个模型共用本训练函数，仅 train_loader 不同（控制变量）
            # S2 两组共用相同的五步训练流程。
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    return losses

def main():
    ap = argparse.ArgumentParser(description="数据增强对比基准评测")
    ap.add_argument("--train-size", type=int, default=dataset.DEFAULT_TRAIN_SIZE)
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--device", type=str, default="auto")
    # S3 对比时从训练集留出 20%，--full 用全部训练图像生成提交权重。
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    RESULT_DIR = BASE_DIR / "results"
    if not args.full:
        RESULT_DIR = RESULT_DIR / "validation"
    scope = "重叠自测" if args.full else "留出验证"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"请求配置: train={args.train_size} test={args.test_size} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr}")
    print(f"使用设备: {device}")

    # S3 明确读取随包数据，避免因启动目录不同而下载或生成替代数据。
    data_dir = Path(dataset.__file__).resolve().parent / "data"
    if not all((data_dir / f).is_file() for f in ("train.npz", "test.npz")):
        raise FileNotFoundError("请使用随包 MNIST 数据")
    train, test = dataset.load_benchmark(args.train_size, args.test_size, args.seed, cache_dir=str(data_dir))
    if not args.full:
        import hashlib
        keys = [hashlib.sha256(img.tobytes()).digest() for img in train["images"]]
        order = np.random.default_rng(args.seed).permutation(len(keys))
        held = {keys[i] for i in order[:len(keys)//5]}
        mask = np.array([k in held for k in keys])
        test = {k:v[mask] for k,v in train.items()}
        train = {k:v[~mask] for k,v in train.items()}
    args.train_size, args.test_size = len(train["labels"]), len(test["labels"])
    print(f"训练 {args.train_size}，{scope} {args.test_size}")
    x_tr, y_tr = build_tensors(train)
    x_te, y_te = build_tensors(test)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # 测试集（两个模型共用，只做标准化，无随机增强）
    # dataset.py 已返回 [0,1] 归一化的 Tensor，此处仅做 (x - mean) / std
    test_ds = TensorDataset(x_te.sub(MEAN).div(STD), y_te)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    # ---------- 基线模型（训练集：仅标准化，无随机增强） ----------
    print("\n===== 训练基线模型（无数据增强）=====")
    base_ds = TensorDataset(x_tr.sub(MEAN).div(STD), y_tr)
    g = torch.Generator().manual_seed(args.seed)
    base_loader = DataLoader(base_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    # S4 用相同的初始参数和独立的同种子采样器控制变量。
    import copy
    base_model = LeNet()
    aug_model = copy.deepcopy(base_model)
    base_losses = train_one("baseline", base_model, base_loader, device,
                            args.epochs, args.lr)
    torch.save(base_model.state_dict(), RESULT_DIR / "baseline_model.pth")
    print(f"[baseline] 模型已保存: {RESULT_DIR / 'baseline_model.pth'}")

    # ---------- 数据增强模型（训练集：RandomAffine + ToTensor + Normalize） ----------
    print("\n===== 训练数据增强模型 =====")
    # 随机增强：PIL 图像 -> Tensor。这里先把 np 数组转 PIL（ToTensor 负责归一化）
    from PIL import Image

    # S5 每次读取时重新抽取角度、位移和缩放值，不缓存增强后的结果。
    class AugmentedDigits(torch.utils.data.Dataset):
        def __init__(self, images, labels):
            self.images = images[:, 0].mul(255).round().byte().numpy()
            self.labels = labels
            self.transform = make_augment_transform()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            return self.transform(Image.fromarray(self.images[index])), self.labels[index]

    aug_ds = AugmentedDigits(x_tr, y_tr)
    g2 = torch.Generator().manual_seed(args.seed)
    aug_loader = DataLoader(aug_ds, batch_size=args.batch_size, shuffle=True, generator=g2)

    aug_losses = train_one("augmented", aug_model, aug_loader, device,
                           args.epochs, args.lr)
    torch.save(aug_model.state_dict(), RESULT_DIR / "augmented_model.pth")
    print(f"[augmented] 模型已保存: {RESULT_DIR / 'augmented_model.pth'}")

    # ---------- 公平评测（同一份未增强测试集） ----------
    print("\n===== 公平评测（同一份未增强测试集）=====")
    base_acc, base_cls, base_cm, base_ms = evaluate(base_model, test_loader, device)
    aug_acc, aug_cls, aug_cm, aug_ms = evaluate(aug_model, test_loader, device)
    diff = aug_acc - base_acc

    params = count_parameters(base_model)

    # ---------- 结果落盘 ----------
    # augmented_loss_history.csv（epoch, loss）
    import csv
    with open(RESULT_DIR / "augmented_loss_history.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss"])
        for e, l in enumerate(aug_losses, start=1):
            w.writerow([e, f"{l:.6f}"])

    # comparison_test_results.csv（model, class, accuracy，与教师测试格式一致）
    rows = [
        {"model": "baseline", "class": "overall", "accuracy": base_acc},
        {"model": "augmented", "class": "overall", "accuracy": aug_acc},
    ]
    for i in range(NUM_CLASSES):
        rows.append({"model": "baseline", "class": str(i), "accuracy": base_cls[i]})
        rows.append({"model": "augmented", "class": str(i), "accuracy": aug_cls[i]})
    with open(RESULT_DIR / "comparison_test_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "class", "accuracy"])
        w.writeheader()
        w.writerows(rows)

    results = {
        # S6 标明数据来源及题目规定的平均准确率。
        "evaluation": scope, "seed": args.seed,
        "mean_accuracy": (base_acc + aug_acc) / 2,
        "model": "LeNet",
        "train_size": args.train_size, "test_size": args.test_size,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "parameters": params,
        "baseline": {"test_accuracy": base_acc, "class_accuracies": base_cls,
                     "ms_per_sample": base_ms,
                     "loss_history": base_losses, "confusion_matrix": base_cm.tolist()},
        "augmented": {"test_accuracy": aug_acc, "class_accuracies": aug_cls,
                      "ms_per_sample": aug_ms,
                      "loss_history": aug_losses, "confusion_matrix": aug_cm.tolist()},
        "accuracy_difference": diff,
    }
    with open(RESULT_DIR / "data_augmentation_results.json", "w",
              encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(RESULT_DIR / "data_augmentation_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline", "augmented"])
        w.writerow(["test_accuracy", f"{base_acc:.2f}", f"{aug_acc:.2f}"])
        w.writerow(["parameters", params, params])
        w.writerow(["ms_per_sample", f"{base_ms:.4f}", f"{aug_ms:.4f}"])
        for i in range(NUM_CLASSES):
            w.writerow([f"class_{i}_accuracy", f"{base_cls[i]:.2f}", f"{aug_cls[i]:.2f}"])

    # ---------- 曲线 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 增强模型损失曲线（教师测试要求：横坐标整数 Epoch 1~N，纵坐标训练损失）
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), aug_losses, marker="o")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("LeNet Training Loss with Data Augmentation")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "augmented_loss_curve.png", dpi=150)
        plt.close()
        # 两模型损失曲线对比
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), base_losses, marker="o",
                 label="Baseline (no augmentation)")
        plt.plot(range(1, args.epochs + 1), aug_losses, marker="s",
                 label="Augmented (RandomAffine)")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("LeNet Training Loss Comparison")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "comparison_loss_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # ---------- 可读报告 ----------
    print("\n" + "=" * 66)
    print("数据增强对比基准评测报告（Benchmark Results）")
    print("=" * 66)
    print(f"模型结构    : LeNet（参数量 {params:,}，两模型相同）")
    print(f"基线模型    : 测试准确率 {base_acc:.2f}%   时延 {base_ms:.4f} ms/样本")
    print(f"增强模型    : 测试准确率 {aug_acc:.2f}%   时延 {aug_ms:.4f} ms/样本")
    print(f"准确率差值  : {diff:+.2f} 个百分点")
    print("\n各类别准确率（基线 vs 增强）:")
    for i in range(NUM_CLASSES):
        print(f"  数字 {i}: {base_cls[i]:6.2f}%  vs  {aug_cls[i]:6.2f}%")
    print("\n基线模型混淆矩阵（行=真实，列=预测）:")
    print(base_cm)
    print("\n增强模型混淆矩阵（行=真实，列=预测）:")
    print(aug_cm)
    print("-" * 66)
    # S6 不用与训练集重叠的自测准确率判断增强效果。
    if args.full:
        print("全量训练结束。随包自测集与训练集重叠，增强效果请看 validation。")
    elif diff > 0:
        print("结论：数据增强模型的测试准确率更高。")
    elif diff < 0:
        print("结论：本次实验中数据增强模型准确率略低，应结合增强强度、训练难度与随机因素分析。")
    else:
        print("结论：两个模型测试准确率相同。")
    print(f"结果已保存: {RESULT_DIR}")

if __name__ == "__main__":
    main()
