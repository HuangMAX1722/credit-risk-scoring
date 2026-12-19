"""D12 评测脚本：逐条运行 20 条评测样本，记录延迟与 Token，生成 docs/evaluation.md。

运行：python src/evaluate.py
输入：data/eval_samples.csv
输出：data/eval_results.csv、docs/evaluation.md

口径：每条样本走与界面一致的完整链路（模型预测 → SHAP 因子 → 大模型摘要）。
延迟分两项记录：
- model_latency_ms：只做特征整理 + 模型预测的耗时；
- e2e_latency_s：端到端耗时，包含 SHAP 与大模型调用等待时间。
"""
import sys
import time
from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import pandas as pd  # noqa: E402

from predict import predict_one  # noqa: E402
from prompt import summarize_risk  # noqa: E402
from service import RAW_FIELDS, run_summary, to_record  # noqa: E402

SAMPLES_PATH = BASE_DIR / "data" / "eval_samples.csv"
RESULTS_PATH = BASE_DIR / "data" / "eval_results.csv"
REPORT_PATH = BASE_DIR / "docs" / "evaluation.md"

# DeepSeek 官方定价（元 / 百万 tokens），来源见文档引用
PRICE_INPUT_CACHE_MISS = 2.0
PRICE_OUTPUT = 3.0
PRICING_URL = "https://api-docs.deepseek.com/zh-cn/quick_start/pricing"


def run_eval() -> pd.DataFrame:
    samples = pd.read_csv(SAMPLES_PATH, encoding="utf-8-sig")
    rows = []
    for _, s in samples.iterrows():
        raw = {k: (s[k].item() if hasattr(s[k], "item") else s[k]) for k in RAW_FIELDS}
        true_label = int(s["true_label"])

        t0 = time.perf_counter()
        _ = predict_one(to_record(raw))
        model_ms = int((time.perf_counter() - t0) * 1000)

        t_start = time.perf_counter()
        error = ""
        try:
            res = run_summary(raw)
        except Exception as e:  # 整条链路异常也要记录，不得跳过
            e2e = time.perf_counter() - t_start
            rows.append({
                "sample_id": s["sample_id"], "row_index": int(s["row_index"]),
                "true_label": true_label, "probability": None, "pred_label": None,
                "is_default": None, "risk_level": "", "correct": False,
                "model_latency_ms": model_ms, "llm_latency_ms": 0,
                "e2e_latency_s": round(e2e, 3),
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "summary_source": "error", "failed": True,
                "error": f"{type(e).__name__}: {str(e)[:100]}",
            })
            continue
        e2e = time.perf_counter() - t_start

        pred_label = 1 if res["is_default"] else 0
        rows.append({
            "sample_id": s["sample_id"],
            "row_index": int(s["row_index"]),
            "true_label": true_label,
            "probability": res["probability"],
            "pred_label": pred_label,
            "is_default": res["is_default"],
            "risk_level": res["risk_level"],
            "correct": pred_label == true_label,
            "model_latency_ms": model_ms,
            "llm_latency_ms": res["latency_ms"],
            "e2e_latency_s": round(e2e, 3),
            "prompt_tokens": res["usage"].get("prompt_tokens", 0),
            "completion_tokens": res["usage"].get("completion_tokens", 0),
            "total_tokens": res["usage"].get("total_tokens", 0),
            "summary_source": res["summary_source"],
            "failed": False,
            "error": error,
        })
    return pd.DataFrame(rows)


def _case_detail(samples: pd.DataFrame, r: pd.Series) -> str:
    """截取一条样本的关键输入字段，便于在文档里复现。"""
    s = samples.loc[samples["sample_id"] == r["sample_id"]].iloc[0]
    keys = ["LIMIT_BAL", "AGE", "PAY_0", "PAY_2", "PAY_3", "BILL_AMT1", "PAY_AMT1"]
    desc = "、".join(f"{k}={s[k]}" for k in keys)
    return f"样本 {r['sample_id']}（数据集行号 {int(r['row_index'])}），关键输入：{desc}"


def build_report(res: pd.DataFrame, samples: pd.DataFrame) -> str:
    n = len(res)
    correct = int(res["correct"].sum())
    tp = int(((res["pred_label"] == 1) & (res["true_label"] == 1)).sum())
    fp = int(((res["pred_label"] == 1) & (res["true_label"] == 0)).sum())
    fn = int(((res["pred_label"] == 0) & (res["true_label"] == 1)).sum())
    tn = int(((res["pred_label"] == 0) & (res["true_label"] == 0)).sum())

    model_mean = res["model_latency_ms"].mean()
    model_max = res["model_latency_ms"].max()
    llm_mean = res.loc[res["summary_source"] == "llm", "llm_latency_ms"].mean()
    llm_max = res.loc[res["summary_source"] == "llm", "llm_latency_ms"].max()
    e2e_mean = res["e2e_latency_s"].mean()
    e2e_max = res["e2e_latency_s"].max()

    total_in = int(res["prompt_tokens"].sum())
    total_out = int(res["completion_tokens"].sum())
    total_tok = int(res["total_tokens"].sum())
    llm_ok = int((res["summary_source"] == "llm").sum())
    fallback = int((res["summary_source"] == "template").sum())
    failed = int(res["failed"].sum())

    cost_total = total_in / 1e6 * PRICE_INPUT_CACHE_MISS + total_out / 1e6 * PRICE_OUTPUT
    cost_per = cost_total / n if n else 0

    lines = []
    lines.append("# 评测记录（D12）")
    lines.append("")
    lines.append(f"评测日期：{date.today().isoformat()}")
    lines.append("")
    lines.append("## 1. 评测口径")
    lines.append("")
    lines.append("- 数据来源：UCI Default of Credit Card Clients 测试集（`train_test_split`，`test_size=0.2, stratify=y, random_state=42`，共 6000 行，违约率 22.12%）。")
    lines.append("- 抽样方式：在测试集上用最终模型预测概率分层，固定随机种子 42 抽取 20 条；**按预测风险层级分层，不是按真实标签挑选，也不手工修改特征值**。")
    lines.append("- 样本构成：低风险（概率 < 0.30）8 条、中风险（0.30 ≤ 概率 < 0.50）7 条、高风险（概率 ≥ 0.50）5 条；其中阈值两侧最接近 0.30 的各 1 条作为边界样本（共 2 条）。")
    lines.append("- 生成脚本：`src/make_eval_samples.py` → `data/eval_samples.csv`；评测脚本：`src/evaluate.py` → `docs/evaluation.md`。")
    lines.append("- 判定口径：模型概率 ≥ 0.30 判违约；风险等级由概率区间决定（≥0.50 高、≥0.30 中、其余低）；大模型只做文字摘要，不参与判定。")
    lines.append("")
    lines.append("## 2. 逐条结果")
    lines.append("")
    lines.append("| 编号 | 真实标签 | 违约概率 | 判定(阈值0.30) | 风险等级 | 是否正确 | 模型耗时(ms) | 端到端耗时(s) | 输入Token | 输出Token | 摘要来源 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in res.iterrows():
        prob = "—" if pd.isna(r["probability"]) else f"{r['probability']:.4f}"
        judge = "—" if pd.isna(r["pred_label"]) else ("违约" if r["pred_label"] == 1 else "正常")
        ok = "✓" if r["correct"] else "✗"
        lines.append(
            f"| {r['sample_id']} | {int(r['true_label'])} | {prob} | {judge} | {r['risk_level']} | {ok} | "
            f"{int(r['model_latency_ms'])} | {r['e2e_latency_s']:.3f} | {int(r['prompt_tokens'])} | "
            f"{int(r['completion_tokens'])} | {r['summary_source']} |"
        )
    lines.append("")
    lines.append("## 3. 汇总指标")
    lines.append("")
    lines.append(f"- 判定正确：{correct}/{n}（{correct / n:.0%}，仅作小样本体验参考，不代表总体指标；总体指标见 D6/D7 的测试集评估）")
    lines.append(f"- 按阈值 0.30 的混淆矩阵：TN={tn}，FP={fp}，FN={fn}，TP={tp}")
    lines.append(f"- 链路失败：{failed} 条；摘要来源：llm {llm_ok} 条，template 降级 {fallback} 条")
    lines.append("")
    lines.append("### 延迟")
    lines.append("")
    lines.append("| 指标 | 均值 | 最大值 |")
    lines.append("|---|---|---|")
    lines.append(f"| 仅模型（特征整理+预测） | {model_mean:.1f} ms | {model_max:.0f} ms |")
    lines.append(f"| 仅大模型摘要耗时（`latency_ms`，仅统计 llm 成功样本） | {llm_mean:.0f} ms | {llm_max:.0f} ms |")
    lines.append(f"| 端到端（预测+SHAP+大模型） | {e2e_mean:.2f} s | {e2e_max:.2f} s |")
    lines.append("")
    lines.append("### Token 与成本估算")
    lines.append("")
    lines.append(f"- 20 条合计：输入 {total_in} tokens，输出 {total_out} tokens，总计 {total_tok} tokens")
    lines.append(f"- 平均每条：输入 {total_in / n:.0f}、输出 {total_out / n:.0f}、合计 {total_tok / n:.0f} tokens")
    lines.append(f"- 单价来源：DeepSeek API 官方价格页（{PRICING_URL}，查询日期 {date.today().isoformat()}），deepseek-chat：输入（缓存未命中）{PRICE_INPUT_CACHE_MISS} 元/百万 tokens，输出 {PRICE_OUTPUT} 元/百万 tokens。")
    lines.append("- 成本估算公式（保守按缓存全部未命中计）：`成本(元) = 输入tokens / 1,000,000 × 2 + 输出tokens / 1,000,000 × 3`")
    lines.append(f"- 20 条合计估算成本：约 {cost_total:.6f} 元；平均单次完整链路约 {cost_per:.6f} 元（约 {cost_per * 100:.4f} 分）。")
    lines.append("")
    lines.append("## 4. 失败案例")
    lines.append("")
    lines.append("以下错判均来自本次 20 条真实评测结果，未剔除。")
    lines.append("")

    wrong = res[~res["correct"] & ~res["failed"]]
    case_no = 0
    # 优先展示：边界错判、假阴性（漏判违约）、假阳性（高估风险）
    wrong_sorted = wrong.assign(
        boundary=wrong["sample_id"].map(samples.set_index("sample_id")["is_boundary"])
    ).sort_values(["boundary", "probability"], ascending=[False, False])

    seen = set()
    for _, r in wrong_sorted.iterrows():
        if case_no >= 3:
            break
        if r["sample_id"] in seen:
            continue
        seen.add(r["sample_id"])
        case_no += 1
        is_fn = r["true_label"] == 1 and r["pred_label"] == 0
        kind = "漏判违约（假阴性）" if is_fn else "误判违约（假阳性）"
        lines.append(f"### 失败案例 {case_no}：{kind} — {r['sample_id']}")
        lines.append("")
        lines.append(f"- 输入：{_case_detail(samples, r)}")
        lines.append(f"- 实际输出：违约概率 {r['probability']:.4f}，按阈值 0.30 判为「{'违约' if r['pred_label'] == 1 else '正常'}」，风险等级「{r['risk_level']}」；真实标签为 {int(r['true_label'])}（{'违约' if r['true_label'] == 1 else '正常'}）")
        if is_fn:
            lines.append("- 原因分析：模型给出的概率低于 0.30，但该客户实际违约。阈值 0.30 是为了提高召回率而调低的，仍会漏掉一部分特征不够极端的违约客户；同时 SHAP 解释反映的是模型行为，不等于业务因果。")
            lines.append("- 修复动作：不针对单条样本改阈值；在业务侧把这类客户纳入人工复核名单，并持续收集真实表现做阈值复评。")
        else:
            lines.append("- 原因分析：模型概率越过 0.30 阈值，但该客户实际未违约，属于阈值偏低带来的误报成本；样本量小，单条结果仅作体验参考。")
            lines.append("- 修复动作：若业务更在意精确率，可比较阈值 0.35/0.40 的精确率-召回率权衡，而不是针对单条样本调参。")
        lines.append("")

    # 降级路径作为受控验证案例（明确标注为受控触发，不冒充自然失败）
    fb = summarize_risk(
        probability=0.6783, is_default=True, threshold=0.3,
        top_factors=[{"feature": "PAY_0", "shap_value": 1.5756, "direction": "推高违约风险"}],
        use_llm=False,
    )
    case_no += 1
    lines.append(f"### 失败案例 {case_no}：大模型不可用时的降级 — 受控验证（非评测过程中的自然失败）")
    lines.append("")
    lines.append("- 输入：概率 0.6783、判定违约、阈值 0.30、SHAP 因子 PAY_0(+1.5756)，以 `use_llm=False` 模拟大模型调用失败。")
    lines.append(f"- 实际输出：summary_source=`{fb['summary_source']}`，reasons={fb['reasons']}，usage 全 0，latency_ms={fb['latency_ms']}。")
    lines.append("- 原因：大模型接口可能因网络、限流、Key 失效或返回字段不足而失败；若直接透传异常，整条链路会不可用。")
    lines.append("- 修复动作：`src/prompt.py` 中 `summarize_risk()` 捕获异常并回退到规则模板，标记 `summary_source=template`，判定结论仍来自模型概率与阈值，保证页面一定能给出结果。")
    lines.append("")
    if failed > 0:
        lines.append(f"本次评测中链路异常 {failed} 条（见下表）：")
        lines.append("")
        for _, r in res[res["failed"]].iterrows():
            lines.append(f"- {r['sample_id']}：{r['error']}")
        lines.append("")

    lines.append("## 5. 结论与局限")
    lines.append("")
    lines.append("- 小样本评测只用于体验检查（能否跑通、多快、花多少 Token），统计意义上的效果以 D6/D7 在 6000 条测试集上的指标为准。")
    lines.append("- 单次完整链路的成本主要是大模型摘要的 Token，模型预测与 SHAP 都在本地完成。")
    lines.append("- 已知局限：单期随机划分、非小微企业数据、未做时间外验证、大模型摘要不保证事实一致性（已用规则约束+降级兜底缓解）。")
    lines.append("")
    return "\n".join(lines)


def main():
    res = run_eval()
    res.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
    samples = pd.read_csv(SAMPLES_PATH, encoding="utf-8-sig")
    report = build_report(res, samples)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"评测完成：{len(res)} 条，正确 {int(res['correct'].sum())} 条，"
          f"llm {int((res['summary_source'] == 'llm').sum())} 条，"
          f"template {int((res['summary_source'] == 'template').sum())} 条，"
          f"异常 {int(res['failed'].sum())} 条")
    print(f"端到端均值 {res['e2e_latency_s'].mean():.2f}s，最大 {res['e2e_latency_s'].max():.2f}s")
    print(f"Token 合计 {int(res['total_tokens'].sum())}；结果：{RESULTS_PATH}；报告：{REPORT_PATH}")


if __name__ == "__main__":
    main()