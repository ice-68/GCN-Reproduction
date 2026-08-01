from dataset.dataset import ASD_Dataset
from dataset.dataloader import get_dataloader


dataset = ASD_Dataset()
loader = get_dataloader(dataset, batch_size=16)

for batch in loader:
    print(batch)
    print("----------------")
    print("node features:", batch.x.shape)
    print("edges:", batch.edge_index.shape)
    print("labels:", batch.y.shape)
    print(batch.y)
    break
