import os

# 目标文件夹路径（替换为你的 face 文件夹路径）
folder_path = "D:/PycharmProjects/AffectGPT/dataset/mer2025-dataset/face"

# 遍历文件夹中的所有子文件夹
for subfolder in os.listdir(folder_path):
    subfolder_path = os.path.join(folder_path, subfolder)
    if not os.path.isdir(subfolder_path):
        continue  # 跳过非文件夹项

    # 遍历子文件夹中的文件
    for filename in os.listdir(subfolder_path):
        file_path = os.path.join(subfolder_path, filename)
        if os.path.isfile(file_path) and filename.endswith(".npy"):  # 只处理 .npy 文件
            # 提取原文件名的数字部分（如 sample_00000014 → 00000014）
            num_part = subfolder.split("_")[-1]
            # 新文件名：samplenew3_00000014.npy（根据你的需求调整前缀）
            new_filename = f"samplenew3_{num_part}.npy"
            new_file_path = os.path.join(subfolder_path, new_filename)

            # 重命名文件
            os.rename(file_path, new_file_path)
            print(f"重命名：{filename} → {new_filename}")

print("所有文件重命名完成！")