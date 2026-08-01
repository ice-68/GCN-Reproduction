from dataset.dataset import ASD_Dataset


dataset = ASD_Dataset()

graph_ids = set(dataset.subject_ids)
label_ids = set(dataset.labels["SUB_ID"].astype(int))

print("graph count:", len(graph_ids))
print("label count:", len(label_ids))
print("graph without label:", len(graph_ids - label_ids))
print("label without graph:", len(label_ids - graph_ids))
