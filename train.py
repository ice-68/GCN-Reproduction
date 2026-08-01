import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.optim import Adam
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from dataset.dataset import ASD_Dataset
from model.model_gcn import GCN


PROJECT_ROOT = Path(__file__).resolve().parent
METRIC_KEYS = ["accuracy", "sensitivity", "specificity", "auc"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a GCN on ABIDE CC200 graphs with stratified K-fold CV."
    )
    parser.add_argument("--graph-dir", type=Path, default=PROJECT_ROOT / "data" / "graphs")
    parser.add_argument("--label-file", type=Path, default=PROJECT_ROOT / "data" / "labels.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--out-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--patience", type=int, default=10)
    return parser.parse_args()


def evaluate(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(
                batch.x,
                batch.edge_index,
                batch.edge_attr,
                batch.batch,
            )
            prob = torch.softmax(logits, dim=1)[:, 1]
            pred = logits.argmax(dim=1)
            y_true.append(batch.y.cpu())
            y_pred.append(pred.cpu())
            y_prob.append(prob.cpu())

    y_true = torch.cat(y_true).numpy()
    y_pred = torch.cat(y_pred).numpy()
    y_prob = torch.cat(y_prob).numpy()

    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
    auc = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) > 1
        else float("nan")
    )

    return {
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc,
    }


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    dataset = ASD_Dataset(
        graph_dir=args.graph_dir,
        label_file=args.label_file,
    )
    all_indices = np.arange(len(dataset))
    if args.limit_samples is not None:
        all_indices = all_indices[: args.limit_samples]

    y = dataset.y.numpy()[all_indices]
    n_splits = min(args.folds, len(all_indices))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)

    fold_metrics = []
    total_seconds = 0.0

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(all_indices, y),
        start=1,
    ):
        if args.val_fraction > 0:
            sss = StratifiedShuffleSplit(
                n_splits=1,
                test_size=args.val_fraction,
                random_state=args.seed + fold,
            )
            inner_train_idx, inner_val_idx = next(
                sss.split(train_idx, y[train_idx])
            )
            train_subset = Subset(
                dataset,
                all_indices[train_idx[inner_train_idx]].tolist(),
            )
            val_subset = Subset(
                dataset,
                all_indices[train_idx[inner_val_idx]].tolist(),
            )
            val_loader = DataLoader(
                val_subset,
                batch_size=args.batch_size,
                shuffle=False,
            )
        else:
            train_subset = Subset(dataset, all_indices[train_idx].tolist())
            val_loader = None
        test_subset = Subset(dataset, all_indices[test_idx].tolist())
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
        )
        test_loader = DataLoader(
            test_subset,
            batch_size=args.batch_size,
            shuffle=False,
        )

        model = GCN(
            in_channels=200,
            hidden_channels=args.hidden_channels,
            out_channels=args.out_channels,
            num_classes=2,
            dropout=args.dropout,
        ).to(device)

        optimizer = Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        fold_start = time.time()
        train_loss_history = []
        train_acc_history = []
        val_acc_history = []
        best_val_acc = -1.0
        best_state = None
        best_epoch = 0
        patience_counter = 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                logits = model(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    batch.batch,
                )
                loss = criterion(logits, batch.y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                correct += (logits.argmax(dim=1) == batch.y).sum().item()
                total += batch.y.size(0)

            avg_loss = total_loss / len(train_loader)
            train_acc = correct / total
            train_loss_history.append(avg_loss)
            train_acc_history.append(train_acc)

            if val_loader is not None:
                val_metrics = evaluate(model, val_loader, device)
                val_acc = val_metrics["accuracy"]
                val_acc_history.append(val_acc)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
                    patience_counter = 0
                else:
                    patience_counter += 1
            else:
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = args.epochs

            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(
                    f"[fold {fold}/{n_splits}] "
                    f"epoch {epoch}/{args.epochs} "
                    f"loss {avg_loss:.4f} "
                    f"acc {train_acc:.4f}"
                )
                if val_loader is not None:
                    print(
                        f"[fold {fold}/{n_splits}] "
                        f"val_acc {val_acc:.4f} "
                        f"best_epoch {best_epoch}"
                    )

            if val_loader is not None and patience_counter >= args.patience:
                print(
                    f"[fold {fold}/{n_splits}] early stop at epoch {epoch}, "
                    f"best_epoch {best_epoch}"
                )
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        metrics = evaluate(model, test_loader, device)
        metrics["fold"] = fold
        metrics["best_epoch"] = best_epoch
        metrics["train_samples"] = len(train_idx)
        metrics["test_samples"] = len(test_idx)
        metrics["train_loss_history"] = train_loss_history
        metrics["train_acc_history"] = train_acc_history
        metrics["val_acc_history"] = val_acc_history
        metrics["seconds"] = time.time() - fold_start
        total_seconds += metrics["seconds"]
        fold_metrics.append(metrics)
        print(f"[fold {fold}/{n_splits}] test {metrics}")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    means = {
        key: float(np.nanmean([m[key] for m in fold_metrics]))
        for key in METRIC_KEYS
    }
    stds = {
        key: float(np.nanstd([m[key] for m in fold_metrics]))
        for key in METRIC_KEYS
    }

    print("\nCV summary")
    for key in METRIC_KEYS:
        print(f"{key}: {means[key]:.4f} +- {stds[key]:.4f}")
    print(f"total time: {total_seconds:.1f}s")

    config = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    summary = {
        "config": config,
        "n_samples": len(all_indices),
        "fold_metrics": fold_metrics,
        "mean": means,
        "std": stds,
        "total_seconds": total_seconds,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "cv_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"saved: {summary_path}")


if __name__ == "__main__":
    main()
