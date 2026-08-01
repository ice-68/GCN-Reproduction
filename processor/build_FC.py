import os
import numpy as np
import matplotlib.pyplot as plt


# ============================
# 路径设置
# ============================

input_dir = r"C:\Users\28439\Desktop\论文复现\data\CC200\rois_cc200"

output_dir = r"C:\Users\28439\Desktop\论文复现\data\processed"

os.makedirs(output_dir, exist_ok=True)



# ============================
# 读取 .1D
# ============================

def load_timeseries(path):

    """
    C-PAC CC200:

    output:
    T × 200
    """

    ts = np.loadtxt(path)

    return ts



# ============================
# 计算 Functional Connectivity
# ============================

def compute_fc(timeseries):

    """
    input:
        T × 200

    output:
        200 × 200
    """

    fc = np.corrcoef(
        timeseries.T
    )


    # 防止异常值
    fc = np.nan_to_num(
        fc
    )


    return fc



# ============================
# 单个测试
# ============================

test_file = os.path.join(
    input_dir,
    "Caltech_0051456_rois_cc200.1D"
)


ts = load_timeseries(test_file)


print("Time series shape:")
print(ts.shape)


fc = compute_fc(ts)


print("FC shape:")
print(fc.shape)



# 检查
assert ts.shape[1] == 200
assert fc.shape == (200,200)



plt.imshow(fc)

plt.colorbar()

plt.title(
    "Functional Connectivity"
)

plt.show()



# ============================
# 批量转换
# ============================

count = 0


for file in os.listdir(input_dir):


    if not file.endswith(".1D"):
        continue



    file_path=os.path.join(
        input_dir,
        file
    )

    try:

        ts = load_timeseries(file_path)


    except Exception as e:

        print("读取失败:", file)
        print(e)
        continue

    # 空文件检查

    if ts.size == 0:
        print("空文件:", file)

        continue

    # 维度检查

    if len(ts.shape) != 2 or ts.shape[1] != 200:
        print(
            "格式异常:",
            file,
            ts.shape
        )

        continue


    # FC
    fc=compute_fc(ts)



    # 保存名字保持一致

    save_name=file.replace(
        ".1D",
        ".npy"
    )



    save_path=os.path.join(
        output_dir,
        save_name
    )



    np.save(
        save_path,
        fc
    )


    count+=1


    print(
        f"{count}:",
        save_name,
        fc.shape
    )



print("================")
print(
    "Finished:",
    count
)
print("================")



