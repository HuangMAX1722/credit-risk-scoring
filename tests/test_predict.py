"""核心预测链路单元测试（D12）。

覆盖：特征校验（缺失/多余/顺序）、概率范围、阈值判定边界、衍生特征、风险等级、摘要降级。
"""
import predict
from predict import predict_one
from prompt import risk_level_of, summarize_risk
from service import checkpoint, to_record


def test_missing_feature_raises(high_risk_record):
    bad = dict(high_risk_record)
    bad.pop("PAY_0")
    try:
        predict_one(bad)
        assert False, "缺少特征时应当抛出 ValueError"
    except ValueError as e:
        assert "特征不匹配" in str(e)


def test_extra_feature_raises(high_risk_record):
    bad = dict(high_risk_record)
    bad["unknown_feature"] = 1
    try:
        predict_one(bad)
        assert False, "多余特征时应当抛出 ValueError"
    except ValueError as e:
        assert "特征不匹配" in str(e)


def test_feature_order_does_not_change_result(high_risk_record):
    """特征顺序不影响结果：predict_one 会按检查点顺序重排。"""
    a = predict_one(high_risk_record)
    shuffled = {k: high_risk_record[k] for k in reversed(list(high_risk_record.keys()))}
    b = predict_one(shuffled)
    assert a["probability"] == b["probability"]
    assert a["is_default"] == b["is_default"]


def test_probability_in_range_and_known_sample(high_risk_record):
    r = predict_one(high_risk_record)
    assert 0.0 <= r["probability"] <= 1.0
    assert r["probability"] == 0.6783          # 与 D8/D9 离线结果一致
    assert r["is_default"] is True
    assert r["threshold"] == 0.30


def test_threshold_decision_boundary(high_risk_record, monkeypatch):
    """概率 >= 阈值判违约，略低于阈值判正常。"""
    features = checkpoint["features"]
    import pandas as pd
    row = pd.DataFrame([high_risk_record])[features]
    raw_prob = float(checkpoint["model"].predict_proba(row)[:, 1][0])

    monkeypatch.setattr(predict, "threshold", raw_prob)
    assert predict_one(high_risk_record)["is_default"] is True

    monkeypatch.setattr(predict, "threshold", raw_prob + 1e-6)
    assert predict_one(high_risk_record)["is_default"] is False


def test_to_record_builds_derived_features(high_risk_raw):
    rec = to_record(high_risk_raw)
    assert set(rec.keys()) == set(checkpoint["features"])
    assert rec["total_bill"] == sum(high_risk_raw[f"BILL_AMT{i}"] for i in range(1, 7))
    assert rec["total_pay"] == sum(high_risk_raw[f"PAY_AMT{i}"] for i in range(1, 7))
    assert rec["total_bill"] == 7704
    assert rec["total_pay"] == 689
    assert abs(rec["pay_bill_ratio"] - 689 / 7704) < 1e-4


def test_missing_raw_field_raises(high_risk_raw):
    bad = dict(high_risk_raw)
    bad.pop("LIMIT_BAL")
    try:
        to_record(bad)
        assert False, "缺少原始字段时应当抛出 ValueError"
    except ValueError as e:
        assert "LIMIT_BAL" in str(e)


def test_risk_level_boundaries():
    assert risk_level_of(0.50) == "高风险"
    assert risk_level_of(0.4999) == "中风险"
    assert risk_level_of(0.30) == "中风险"
    assert risk_level_of(0.2999) == "低风险"


def test_summary_fallback_keeps_decision():
    """大模型不可用时降级为模板：不改判定、不产生 Token 用量。"""
    out = summarize_risk(
        probability=0.6783, is_default=True, threshold=0.3,
        top_factors=[{"feature": "PAY_0", "shap_value": 1.5756, "direction": "推高违约风险"}],
        use_llm=False,
    )
    assert out["summary_source"] == "template"
    assert out["risk_level"] == "高风险"
    assert out["usage"]["total_tokens"] == 0
    assert len(out["reasons"]) >= 2 and len(out["suggestions"]) >= 1