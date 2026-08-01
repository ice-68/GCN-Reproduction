import os
import re
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def subject_id_from_filename(file_name: str) -> int:
    name = file_name.replace(".pt", "")
    numbers = re.findall(r"\d+", name)
    if len(numbers) < 2:
        raise ValueError(f"Cannot parse subject id from: {name}")
    return int(numbers[-2])


class ASD_Dataset(Dataset):

    def __init__(self, graph_dir=None, label_file=None):
        super().__init__()
        self.graph_dir = Path(graph_dir) if graph_dir else PROJECT_ROOT / "data" / "graphs"
        self.label_file = Path(label_file) if label_file else PROJECT_ROOT / "data" / "labels.csv"
        self.labels = pd.read_csv(self.label_file)
        self.files = sorted(
            f for f in os.listdir(self.graph_dir)
            if f.endswith(".pt")
        )
        self._subject_ids = [subject_id_from_filename(f) for f in self.files]
        self._y = self._build_labels()
        self._cache = {}

    def _build_labels(self):
        label_map = dict(
            zip(
                self.labels["SUB_ID"].astype(int),
                self.labels["label"].astype(int),
            )
        )
        labels = []
        for sub_id in self._subject_ids:
            if sub_id not in label_map:
                raise ValueError(f"No label for SUB_ID: {sub_id}")
            labels.append(label_map[sub_id])
        return torch.tensor(labels, dtype=torch.long)

    @property
    def y(self):
        return self._y

    @property
    def subject_ids(self):
        return self._subject_ids

    def len(self):
        return len(self.files)

    def get(self, idx):
        if idx not in self._cache:
            file = self.files[idx]
            data = torch.load(
                self.graph_dir / file,
                weights_only=False,
            )
            if data.x is None:
                data.x = torch.eye(data.num_nodes)
            else:
                data.x = data.x.float()
            data.y = self._y[idx].clone()
            self._cache[idx] = data
        return self._cache[idx]
