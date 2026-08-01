from dataset.dataset import ASD_Dataset


dataset = ASD_Dataset()

print("count:", len(dataset))

data = dataset[0]
print(data)
print("node features:", data.x.shape)
print("label:", data.y)

asd = int(dataset.y.sum())
hc = len(dataset.y) - asd
print("ASD:", asd)
print("HC:", hc)
