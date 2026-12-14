import pandas as pd
import numpy as np
import json
import joblib

# 读取已拆分的特征与标签
X = pd.read_csv("data/features.csv")
y = pd.read_csv("data/label.csv").squeeze()

# 复刻 Day4 衍生特征
bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
             "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
pay_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
            "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]

X["total_bill"] = X[bill_cols].sum(axis=1)
X["total_pay"] = X[pay_cols].sum(axis=1)
X["pay_bill_ratio"] = X["total_pay"] / (X["total_bill"] + 1e-6)
X["bill_avg"] = X[bill_cols].mean(axis=1)
X["pay_avg"] = X[pay_cols].mean(axis=1)

# 读取 Day5 筛好的 23 个特征顺序 + 最优参数
with open("data/final_model_result.json") as f:
    final = json.load(f)
keep_features = final["selected_features"]
best_params = final["best_params"]
threshold = 0.30

X_sel = X[keep_features]
print("特征形状：", X_sel.shape)

from sklearn.ensemble import HistGradientBoostingClassifier

# 用最优参数训练最终模型
model = HistGradientBoostingClassifier(random_state=42, **best_params)
model.fit(X_sel, y)

# 打包检查点：模型 + 特征顺序 + 阈值，一起存
checkpoint = {
    "model": model,
    "features": keep_features,
    "threshold": threshold,
    "best_params": best_params,
}

joblib.dump(checkpoint, "data/model_checkpoint.joblib")
print("检查点已保存：data/model_checkpoint.joblib")
