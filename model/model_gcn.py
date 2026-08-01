import torch
import torch.nn as nn

from torch_geometric.nn import GCNConv
from torch_geometric.nn import global_mean_pool


class GCN(nn.Module):

    def __init__(
        self,
        in_channels: int = 200,
        hidden_channels: int = 64,
        out_channels: int = 32,
        num_classes: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.conv1_pos = GCNConv(in_channels, hidden_channels)
        self.conv1_neg = GCNConv(in_channels, hidden_channels)
        self.conv2_pos = GCNConv(hidden_channels, out_channels)
        self.conv2_neg = GCNConv(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_channels, num_classes)

    @staticmethod
    def _split_edge_weight(edge_weight):
        if edge_weight is not None and edge_weight.dim() == 2 and edge_weight.size(1) == 2:
            return edge_weight[:, 0], edge_weight[:, 1]
        return edge_weight, None

    def forward(self, x, edge_index, edge_weight, batch):
        pos_weight, neg_weight = self._split_edge_weight(edge_weight)

        h = self.conv1_pos(x, edge_index, pos_weight)
        if neg_weight is not None:
            h = h + self.conv1_neg(x, edge_index, neg_weight)
        x = torch.relu(h)
        x = self.dropout(x)

        h = self.conv2_pos(x, edge_index, pos_weight)
        if neg_weight is not None:
            h = h + self.conv2_neg(x, edge_index, neg_weight)
        x = torch.relu(h)
        x = self.dropout(x)

        x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x
