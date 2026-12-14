import pandas as pd
import joblib
from pathlib import Path

from predict import predict_one, checkpoint

BASE_DIR = Path(__file__).resolve().parent.parent
features = checkpoint["features"]
model = checkpoint["model"]

# 1. 复刻衍生特征，和训练保持一致
X = pd.read_csv(BASE_DIR / "data" / "features.csv")
bill_cols = ["BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
             "BILL_AMT4", "BILL_AMT5", "BILL_AMT6"]
pay_cols = ["PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
            "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
X["total_bill"] = X[bill_cols].sum(axis=1)
X["total_pay"] = X[pay_cols].sum(axis=1)
X["pay_bill_ratio"] = X["total_pay"] / (X["total_bill"] + 1e-6)
X["bill_avg"] = X[bill_cols].mean(axis=1)
X["pay_avg"] = X[pay_cols].mean(axis=1)

# 2. 取第一条，过滤出检查点需要的特征
record = X.iloc[0].to_dict()
record = {k: v for k, v in record.items() if k in features}

# 3. 用 predict_one 预测
result = predict_one(record)
print("predict_one 结果：", result)

# 4. 对照：直接用检查点模型在同一条数据上预测
row = pd.DataFrame([record])[features]
direct_prob = float(model.predict_proba(row)[:, 1][0])
print("直接模型概率：", round(direct_prob, 4))
print("概率是否一致：", abs(result["probability"] - round(direct_prob, 4)) < 1e-6)

# 5. 反例测试：故意删掉一个特征，应抛 ValueError
bad_record = dict(record)
bad_record.pop("PAY_0")  # 删掉最重要的还款状态特征
try:
    predict_one(bad_record)
    print("⚠️ 没有报错，校验失效了")
except ValueError as e:
    print("✅ 已正确拦截缺失特征：", str(e)[:60])
