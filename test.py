import torch


path = r"C:\Users\28439\Desktop\论文复现\data\graphs\Caltech_0051456_rois_cc200.pt"


data = torch.load(
    path,
    weights_only=False
)


print(data)