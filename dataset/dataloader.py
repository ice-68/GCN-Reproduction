from torch_geometric.loader import DataLoader


def get_dataloader(
        dataset,
        batch_size=16,
        shuffle=True
):

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return loader