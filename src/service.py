"""共享业务层：一条原始客户记录 → 模型预测 → SHAP 局部因子 → 大模型摘要。

FastAPI（src/api.py）、Streamlit 演示界面（app/app.py）和评测脚本（src/evaluate.py）
都调用同一份逻辑，保证三处口径一致：是否违约只看模型概率与阈值。
"""
import sys
from pathlib import Path

# 以文件位置定位项目根目录，不依赖启动目录
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predict import predict_one, checkpoint  # noqa: E402
from prompt import summarize_risk  # noqa: E402

# 原始 23 个字段（接口、界面、评测集统一只收这些）
RAW_FIELDS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]
BILL_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]
DERIVED = {"total_bill", "total_pay", "pay_bill_ratio", "bill_avg", "pay_avg"}


def to_record(raw: dict) -> dict:
    """原始字段 → 补衍生特征 → 按检查点 features 过滤。"""
    missing = [k for k in RAW_FIELDS if k not in raw]
    if missing:
        raise ValueError(f"缺少原始字段：{missing}")

    rec = dict(raw)
    bill_vals = [rec[k] for k in BILL_COLS]
    pay_vals = [rec[k] for k in PAY_COLS]

    rec["total_bill"] = sum(bill_vals)
    rec["total_pay"] = sum(pay_vals)
    rec["pay_bill_ratio"] = rec["total_pay"] / (rec["total_bill"] + 1e-6)
    rec["bill_avg"] = sum(bill_vals) / len(bill_vals)
    rec["pay_avg"] = sum(pay_vals) / len(pay_vals)

    return {k: v for k, v in rec.items() if k in checkpoint["features"]}


_EXPLAINER = None


def get_explainer():
    """TreeExplainer 构建有开销，模块级缓存一份，避免每个请求重建。"""
    global _EXPLAINER
    if _EXPLAINER is None:
        import shap
        _EXPLAINER = shap.TreeExplainer(checkpoint["model"])
    return _EXPLAINER


def local_factors(record: dict, top_k: int = 3):
    """单条样本的 SHAP 局部因子；不可用时返回 None，由调用方决定怎么处理。"""
    row = pd.DataFrame([record])[checkpoint["features"]]
    try:
        values = np.asarray(get_explainer().shap_values(row))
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
        )[:top_k]

        return [
            {
                "feature": name,
                "shap_value": round(val, 4),
                "direction": "推高违约风险" if val > 0 else "降低违约风险",
            }
            for name, val in pairs
        ]
    except Exception:
        return None


def run_summary(raw: dict) -> dict:
    """完整链路：预测概率 → SHAP 因子 → 大模型摘要。

    注意：是否违约只由 predict_one 的概率与阈值决定，AI 只做文字转写。
    """
    record = to_record(raw)
    r = predict_one(record)
    factors = local_factors(record) or []

    text = summarize_risk(
        probability=r["probability"],
        is_default=r["is_default"],
        threshold=r["threshold"],
        top_factors=factors,
    )

    out = {
        "probability": r["probability"],
        "is_default": r["is_default"],
        "threshold": r["threshold"],
        "risk_level": text["risk_level"],
        "summary_source": text["summary_source"],
        "reasons": text["reasons"],
        "suggestions": text["suggestions"],
        "top_factors": factors,
        "usage": text["usage"],
        "latency_ms": text["latency_ms"],
    }
    if "fallback_reason" in text:
        out["fallback_reason"] = text["fallback_reason"]
    return out