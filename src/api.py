import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# 沿用 D8 的路径思路：以文件位置定位，不依赖启动目录
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

from predict import predict_one, checkpoint  # noqa: E402

app = FastAPI(title="信用卡违约风险预测 API", version="0.1.0")

BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
DERIVED = {"total_bill", "total_pay", "pay_bill_ratio", "bill_avg", "pay_avg"}


class Customer(BaseModel):
    """一条客户记录：只收原始字段，衍生特征由服务端计算。"""
    LIMIT_BAL: float = Field(..., description="授信额度（元）")
    SEX: int = Field(..., description="性别 1=男 2=女")
    EDUCATION: int = Field(..., description="教育 1=研究生 2=本科 3=高中 4=其他")
    MARRIAGE: int = Field(..., description="婚姻 1=已婚 2=单身 3=其他")
    AGE: int = Field(..., description="年龄")

    PAY_0: int = Field(..., description="最近一期还款状态，负数=正常，1=逾期1月，2=逾期2月...")
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int

    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    PAY_AMT1: float
    PAY_AMT2: float
    PAY_AMT3: float
    PAY_AMT4: float
    PAY_AMT5: float
    PAY_AMT6: float


# 启动自检：模型需要的特征必须能从原始字段（或衍生计算）得到
_missing = [
    f for f in checkpoint["features"]
    if f not in Customer.model_fields and f not in DERIVED
]
if _missing:
    raise RuntimeError(f"接口字段与模型特征不匹配，缺少：{_missing}")


def to_record(c: Customer) -> dict:
    """原始字段 → 补衍生特征 → 按检查点 features 过滤。"""
    raw = c.model_dump()
    bill_vals = [raw[k] for k in BILL_COLS]
    pay_vals = [raw[k] for k in PAY_COLS]

    raw["total_bill"] = sum(bill_vals)
    raw["total_pay"] = sum(pay_vals)
    raw["pay_bill_ratio"] = raw["total_pay"] / (raw["total_bill"] + 1e-6)
    raw["bill_avg"] = sum(bill_vals) / len(bill_vals)
    raw["pay_avg"] = sum(pay_vals) / len(pay_vals)

    return {k: v for k, v in raw.items() if k in checkpoint["features"]}


@app.get("/health")
def health():
    """健康检查：确认模型已加载、特征数与阈值。"""
    return {
        "status": "ok",
        "model": type(checkpoint["model"]).__name__,
        "n_features": len(checkpoint["features"]),
        "threshold": checkpoint["threshold"],
    }


@app.post("/predict")
def predict(c: Customer):
    """单条预测：判定只来自模型概率与该阈值。"""
    r = predict_one(to_record(c))
    return {
        "probability": r["probability"],
        "is_default": r["is_default"],
        "threshold": r["threshold"],
    }


@app.post("/explain")
def explain(c: Customer):
    """单条解释：优先 SHAP 局部归因，不可用时降级为全局 Top5。"""
    record = to_record(c)
    r = predict_one(record)
    row = pd.DataFrame([record])[checkpoint["features"]]

    try:
        import shap
        explainer = shap.TreeExplainer(checkpoint["model"])
        values = np.asarray(explainer.shap_values(row))

        # 兼容不同 shap 版本的返回形状
        if values.ndim == 3:      # (样本, 特征, 类别)
            values = values[0, :, 1]
        elif values.ndim == 2:    # (样本, 特征)
            values = values[0]
        else:                     # (特征,)
            values = values.ravel()

        pairs = sorted(
            zip(checkpoint["features"], values.tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:3]

        return {
            "probability": r["probability"],
            "is_default": r["is_default"],
            "explanation_type": "local_shap",
            "top_factors": [
                {
                    "feature": name,
                    "shap_value": round(val, 4),
                    "direction": "推高违约风险" if val > 0 else "降低违约风险",
                }
                for name, val in pairs
            ],
            "note": "SHAP 反映模型行为，不等同业务因果",
        }

    except Exception as e:
        top5_path = BASE_DIR / "data" / "shap_top5.json"
        fallback = []
        if top5_path.exists():
            fallback = json.loads(top5_path.read_text(encoding="utf-8")).get("top5_factors", [])
        return {
            "probability": r["probability"],
            "is_default": r["is_default"],
            "explanation_type": "global_fallback",
            "top_factors": fallback,
            "note": f"SHAP 不可用（{type(e).__name__}），降级为全局特征重要性，仅为模型行为参考",
        }
