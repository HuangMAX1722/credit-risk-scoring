"""FastAPI 接口层单元测试（不启动服务器，直接调用路由函数）。"""
import pytest
from pydantic import ValidationError

import api
import service


def test_health():
    r = api.health()
    assert r["status"] == "ok"
    assert r["model"] == "HistGradientBoostingClassifier"
    assert r["n_features"] == 23
    assert r["threshold"] == 0.3


def test_predict_endpoint(high_risk_raw):
    r = api.predict(api.Customer(**high_risk_raw))
    assert r == {"probability": 0.6783, "is_default": True, "threshold": 0.3}


def test_invalid_age_rejected(high_risk_raw):
    bad = dict(high_risk_raw, AGE="ABC")
    with pytest.raises(ValidationError):
        api.Customer(**bad)


def test_summary_endpoint_degraded(high_risk_raw, monkeypatch):
    """接口层不实际调用大模型：替换为模板降级实现，验证返回结构完整。"""
    def fake_summarize(probability, is_default, threshold, top_factors, use_llm=True):
        return {
            "risk_level": "高风险", "summary_source": "template",
            "reasons": ["r1", "r2"], "suggestions": ["s1"],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": 0,
        }

    monkeypatch.setattr(service, "summarize_risk", fake_summarize)
    r = api.summary(api.Customer(**high_risk_raw))
    assert r["probability"] == 0.6783
    assert r["is_default"] is True
    assert r["risk_level"] == "高风险"
    assert r["summary_source"] == "template"
    assert len(r["top_factors"]) == 3
    assert {"usage", "latency_ms", "reasons", "suggestions"} <= set(r.keys())