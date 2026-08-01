import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset import ASD_Dataset
from model.model_gcn import GCN
from torch_geometric.loader import DataLoader


dataset = ASD_Dataset()
loader = DataLoader(dataset, batch_size=16)

model = GCN()

for batch in loader:
    out = model(
        batch.x,
        batch.edge_index,
        batch.edge_attr,
        batch.batch,
    )
    print(out.shape)
    print(out)
    break
