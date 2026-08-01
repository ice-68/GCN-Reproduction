import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def fc_to_graph(
    fc: np.ndarray,
    threshold: float,
    top_k: int = None,
):
    n = fc.shape[0]
    if top_k is not None:
        k = min(top_k, n - 1)
        order = np.argsort(-np.abs(fc), axis=1)[:, :k]
        rows = np.repeat(np.arange(n), k)
        cols = order.ravel()
        mask = rows != cols
        rows = rows[mask]
        cols = cols[mask]
        edge_index = np.stack([rows, cols])
        signed_weights = fc[rows, cols]
    else:
        mask = np.abs(fc) > threshold
        np.fill_diagonal(mask, False)
        edges = np.where(mask)
        edge_index = np.array(edges)
        signed_weights = fc[edges]

    edge_index = torch.tensor(edge_index, dtype=torch.long)
    positive = np.clip(signed_weights, 0.0, None)
    negative = np.clip(-signed_weights, 0.0, None)
    edge_attr = torch.tensor(
        np.stack([positive, negative], axis=1),
        dtype=torch.float,
    )

    return Data(
        x=torch.tensor(fc, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )


def main():
    parser = argparse.ArgumentParser(description="Build signed CC200 FC graphs.")
    parser.add_argument(
        "--fc-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "graphs",
    )
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.fc_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy FC files found in {args.fc_dir}")

    for file in files:
        fc = np.load(file)
        data = fc_to_graph(fc, args.threshold, top_k=args.top_k)
        out_path = args.output_dir / (file.stem + ".pt")
        torch.save(data, out_path)

    print(f"built {len(files)} signed graphs -> {args.output_dir}")
    print(f"threshold: {args.threshold}, top_k: {args.top_k}")


if __name__ == "__main__":
    main()
