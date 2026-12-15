from prompt import summarize_risk

# 用 D9 实测过的那条样本：概率 0.6783，SHAP top3
result = summarize_risk(
    probability=0.6783,
    is_default=True,
    threshold=0.3,
    top_factors=[
        {"feature": "PAY_0", "shap_value": 1.5756, "direction": "推高违约风险"},
        {"feature": "BILL_AMT1", "shap_value": 0.2647, "direction": "推高违约风险"},
        {"feature": "PAY_2", "shap_value": 0.2375, "direction": "推高违约风险"},
    ],
)

import json
print(json.dumps(result, ensure_ascii=False, indent=2))

print("\n===== 降级测试：use_llm=False =====")
fallback = summarize_risk(
    probability=0.6783,
    is_default=True,
    threshold=0.3,
    top_factors=[
        {"feature": "PAY_0", "shap_value": 1.5756, "direction": "推高违约风险"},
    ],
    use_llm=False,
)
print(json.dumps(fallback, ensure_ascii=False, indent=2))
