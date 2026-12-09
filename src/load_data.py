import pandas as pd
from pathlib import Path

raw_file = Path("data/raw/default of credit card clients.xls")
# header=1 跳过第一行说明文字；iloc[:, 1:] 去掉第一列客户ID
df = pd.read_excel(raw_file, header=1).iloc[:, 1:]

# 分出特征和标签
y = df.pop("default payment next month")

# 校验数据（只打印，不卡死程序）
print(f"数据集形状：{df.shape}")
print(f"标签分布：{y.value_counts().to_dict()}")

# 保存
df.to_csv("data/features.csv", index=False)
y.to_csv("data/label.csv", index=False)

print("✅ 数据加载完成")
print(f"特征维度：{df.shape}")
print(f"标签分布：{y.value_counts().to_dict()}")
