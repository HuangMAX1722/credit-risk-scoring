import pandas as pd
import joblib
from pathlib import Path

# 以本脚本所在位置为准定位文件，避免受启动目录影响
BASE_DIR = Path(__file__).resolve().parent.parent
CKPT_PATH = BASE_DIR / "data" / "model_checkpoint.joblib"

checkpoint = joblib.load(CKPT_PATH)
model = checkpoint["model"]
features = checkpoint["features"]
threshold = checkpoint["threshold"]


def predict_one(record: dict) -> dict:
    """
    纯预测函数：接收一条客户特征字典，返回违约概率与风险判定。
    输入：record，特征字典，键名需与训练特征一致。
    输出：probability（违约概率）、is_default（是否违约）、threshold。
    """
    # 1. 校验特征数量，缺失或多余都直接报错，不给出错误结果
    if set(record.keys()) != set(features):
        raise ValueError(
            f"特征不匹配。需要 {len(features)} 个特征，"
            f"缺少 {set(features) - set(record.keys())}，"
            f"多余 {set(record.keys()) - set(features)}"
        )

    # 2. 按检查点里的特征顺序重排，防止顺序错位
    row = pd.DataFrame([record])[features]

    # 3. 预测违约概率（正类 = 1）
    prob = float(model.predict_proba(row)[:, 1][0])

    # 4. 按阈值判定是否违约
    is_default = bool(prob >= threshold)

    return {
        "probability": round(prob, 4),
        "is_default": is_default,
        "threshold": threshold,
    }
