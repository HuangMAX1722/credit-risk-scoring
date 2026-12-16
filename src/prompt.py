import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from feature_names import cn_name

# 路径基于文件位置，不依赖启动目录（沿用 D8/D9 原则）
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 风险等级分界：由概率决定，可复现，不交给大模型
HIGH_RISK_THRESHOLD = 0.50

SYSTEM_PROMPT = """你是信用卡风控辅助助手。你的唯一任务是把已经确定的模型结论，转写成给客户经理看的业务摘要。

必须遵守：
1. 不得修改模型给出的违约概率与判定结论，不得输出与结论矛盾的表述。
2. 只能使用用户提供的风险因子，不得编造未提供的特征或数据。
3. 不得给出投资建议或法律意见，不得承诺结果。
4. 只输出 JSON，不要输出解释文字，不要用 markdown 代码块包裹。
"""


def risk_level_of(probability: float) -> str:
    """风险等级由概率区间决定，保证可复现、可追溯。"""
    if probability >= HIGH_RISK_THRESHOLD:
        return "高风险"
    if probability >= 0.30:
        return "中风险"
    return "低风险"


def build_user_prompt(probability, is_default, threshold, top_factors):
    factors = "\n".join(
        f"- {cn_name(f['feature'])}（{f['feature']}）：SHAP 值 {f['shap_value']}，方向「{f['direction']}」"
        for f in top_factors
    ) or "- （无可用因子）"

    return f"""模型结论（已确定，不得修改）：
- 违约概率：{probability:.2%}
- 决策阈值：{threshold}
- 判定结果：{"违约" if is_default else "正常"}

主要风险因子：
{factors}

任务：
1. 输出 3 条 reasons，说明为什么得出这个概率，每条不超过 30 字；提及因子时使用中文名称，不要写英文代码（如 PAY_0）；
2. 输出 2 到 3 条 suggestions，是面向客户经理的可执行动作，每条不超过 30 字。

请以 JSON 格式输出，格式为：
{{"reasons": ["...", "...", "..."], "suggestions": ["...", "..."]}}
"""


def _template_summary(probability, is_default, top_factors):
    """降级模板：不依赖网络与模型，保证一定能出结果。"""
    top = cn_name(top_factors[0]["feature"]) if top_factors else "综合特征"
    reasons = [
        f"模型违约概率 {probability:.2%}，判定为{'违约' if is_default else '正常'}",
        f"主要风险因子为 {top}",
        "结论由模型概率和决策阈值共同确定",
    ]
    suggestions = [
        "复核该客户近期还款记录",
        "关注额度使用与最低还款情况",
    ]
    return reasons, suggestions


def summarize_risk(probability, is_default, threshold, top_factors, use_llm=True):
    """
    把模型结论转写成业务摘要。
    注意：是否违约只由 probability 与 threshold 决定，本函数不参与判定。
    """
    level = risk_level_of(probability)
    started = time.perf_counter()

    if not use_llm or not API_KEY:
        reasons, suggestions = _template_summary(probability, is_default, top_factors)
        return {
            "risk_level": level,
            "summary_source": "template",
            "reasons": reasons,
            "suggestions": suggestions,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    try:
        client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(
                    probability, is_default, threshold, top_factors)},
            ],
            temperature=0.2,
            max_tokens=400,
            response_format={"type": "json_object"},
        )

        content = resp.choices[0].message.content
        data = json.loads(content)

        reasons = [str(x).strip()[:60] for x in data.get("reasons", []) if str(x).strip()]
        suggestions = [str(x).strip()[:60] for x in data.get("suggestions", []) if str(x).strip()]

        # 字段不足视为失败，走降级，不返回半成品
        if len(reasons) < 2 or len(suggestions) < 1:
            raise ValueError(f"LLM 返回字段不足：reasons={len(reasons)}, suggestions={len(suggestions)}")

        usage = resp.usage
        return {
            "risk_level": level,
            "summary_source": "llm",
            "reasons": reasons,
            "suggestions": suggestions,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    except Exception as e:
        reasons, suggestions = _template_summary(probability, is_default, top_factors)
        return {
            "risk_level": level,
            "summary_source": "template",
            "reasons": reasons,
            "suggestions": suggestions,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "fallback_reason": f"{type(e).__name__}: {str(e)[:80]}",
        }
