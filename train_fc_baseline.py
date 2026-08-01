import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from dataset.dataset import subject_id_from_filename


PROJECT_ROOT = Path(__file__).resolve().parent
METRIC_KEYS = ["accuracy", "sensitivity", "specificity", "auc"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Strong classical baseline on full signed FC edge features."
    )
    parser.add_argument("--fc-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--label-file", type=Path, default=PROJECT_ROOT / "data" / "labels.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "fc_baseline")
    parser.add_argument("--model", choices=["logistic", "svc"], default="svc")
    parser.add_argument("--pca-components", type=int, default=128)
    parser.add_argument("--C", type=float, default=2.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_features(fc_dir, label_file):
    labels = pd.read_csv(label_file)
    label_map = dict(
        zip(
            labels["SUB_ID"].astype(int),
            labels["label"].astype(int),
        )
    )
    files = sorted(fc_dir.glob("*.npy"))
    X = []
    y = []
    rows = []
    upper_idx = np.triu_indices(200, 1)
    for file in files:
        subject_id = subject_id_from_filename(file.name)
        if subject_id not in label_map:
            continue
        fc = np.load(file)
        X.append(fc[upper_idx])
        y.append(label_map[subject_id])
        rows.append((file.name, subject_id))
    return np.array(X), np.array(y), rows


def evaluate(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": acc,
        "sensitivity": tp / (tp + fn) if tp + fn > 0 else 0.0,
        "specificity": tn / (tn + fp) if tn + fp > 0 else 0.0,
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def main():
    args = parse_args()
    X, y, rows = load_features(args.fc_dir, args.label_file)

    if args.model == "svc":
        classifier = SVC(C=args.C, probability=True, random_state=args.seed)
    else:
        classifier = LogisticRegression(C=args.C, max_iter=2000)

    if args.pca_components and args.pca_components < X.shape[1]:
        pipeline = make_pipeline(
            StandardScaler(),
            PCA(n_components=args.pca_components, random_state=args.seed),
            classifier,
        )
    else:
        pipeline = make_pipeline(StandardScaler(), classifier)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        pipeline.fit(X[train_idx], y[train_idx])
        y_pred = pipeline.predict(X[test_idx])
        y_prob = pipeline.predict_proba(X[test_idx])[:, 1]
        metrics = evaluate(y[test_idx], y_pred, y_prob)
        metrics["fold"] = fold
        metrics["train_samples"] = len(train_idx)
        metrics["test_samples"] = len(test_idx)
        fold_metrics.append(metrics)
        print(f"[fold {fold}/{args.folds}] test {metrics}")

    means = {key: float(np.nanmean([m[key] for m in fold_metrics])) for key in METRIC_KEYS}
    stds = {key: float(np.nanstd([m[key] for m in fold_metrics])) for key in METRIC_KEYS}
    print("\nCV summary")
    for key in METRIC_KEYS:
        print(f"{key}: {means[key]:.4f} +- {stds[key]:.4f}")

    summary = {
        "config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "n_samples": len(y),
        "fold_metrics": fold_metrics,
        "mean": means,
        "std": stds,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "cv_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"saved: {summary_path}")


if __name__ == "__main__":
    main()
