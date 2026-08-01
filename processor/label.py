import pandas as pd
import os


phenotype = r"C:\Users\28439\Desktop\论文复现\data\Phenotypic_V1_0b_preprocessed1.csv"

output = r"C:\Users\28439\Desktop\论文复现\data\labels.csv"

df = pd.read_csv(phenotype)


# 只保留需要的列

label_df = df[
    [
        "subject",
        "SUB_ID",
        "DX_GROUP"
    ]
].copy()



# DX_GROUP:
# 1 = ASD
# 2 = Control

label_df["label"] = label_df["DX_GROUP"].apply(
    lambda x: 1 if x == 1 else 0
)



label_df = label_df[
    [
        "subject",
        "SUB_ID",
        "label"
    ]
]



print(label_df.head())

print("\n数量统计:")
print(label_df["label"].value_counts())



label_df.to_csv(
    output,
    index=False
)


print("\n保存完成:",output)