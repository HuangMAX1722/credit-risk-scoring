import os
import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))
from feature_names import cn_name  # noqa: E402


def _load_secrets():
    """云端部署时密钥放在 Streamlit Secrets；本地则读 .env，两边写法兼容。"""
    try:
        for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
            if not os.getenv(k) and k in st.secrets:
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass


_load_secrets()

from service import checkpoint, run_summary  # noqa: E402

# 两条预设样本，方便演示两种结论
PRESETS = {
    "高风险示例（违约概率 0.68）": {
        "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
        "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
        "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
        "BILL_AMT5": 0, "BILL_AMT6": 0,
        "PAY_AMT1": 0, "PAY_AMT2": 689, "PAY_AMT3": 0, "PAY_AMT4": 0,
        "PAY_AMT5": 0, "PAY_AMT6": 0,
    },
    "低风险示例（违约概率 0.06）": {
        "LIMIT_BAL": 500000, "SEX": 1, "EDUCATION": 1, "MARRIAGE": 2, "AGE": 29,
        "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
        "BILL_AMT1": 367965, "BILL_AMT2": 412023, "BILL_AMT3": 445007,
        "BILL_AMT4": 542653, "BILL_AMT5": 483003, "BILL_AMT6": 473944,
        "PAY_AMT1": 55000, "PAY_AMT2": 40000, "PAY_AMT3": 38000,
        "PAY_AMT4": 20239, "PAY_AMT5": 13750, "PAY_AMT6": 13770,
    },
}

RISK_COLORS = {"高风险": "#E5484D", "中风险": "#F76808", "低风险": "#30A46C"}

# 还款状态取值 → 中文选项（-2 无消费，-1 按时还款，0 循环授信，1~8 逾期月数）
REPAY_CN = {
    -2: "无消费",
    -1: "按时还款（全额结清）",
    0: "循环授信（未全额结清）",
    **{i: f"逾期 {i} 个月" for i in range(1, 9)},
}
REPAY_VALUES = list(REPAY_CN.keys())

# 教育程度：界面显示 6 个中文档位，提交时映射回数据集原始编码
# 说明：原始数据仅 1=研究生院 2=大学 3=高中 4=其他，博士并入研究生、大专并入本科层次
EDU_CHOICES = ["博士", "研究生", "本科", "大专", "高中", "其他"]
EDU_VALUE = {"博士": 1, "研究生": 1, "本科": 2, "大专": 2, "高中": 3, "其他": 4}
EDU_CODE_TO_LABEL = {1: "研究生", 2: "本科", 3: "高中", 4: "其他"}

st.set_page_config(page_title="信用卡违约风险预测", layout="wide")

# DeepSeek 风格主题：白底为主、蓝色点缀、圆角卡片、轻边框
THEME_CSS = """
<style>
:root {
  --ds-blue: #4D6BFE;
  --ds-blue-hover: #3B5BFD;
  --ds-blue-soft: #EEF2FF;
  --ds-text: #1F2329;
  --ds-text-2: #6B7280;
  --ds-border: #E5E7EB;
}

/* 整体背景与文字 */
.stApp, [data-testid="stAppViewContainer"] { background: #FFFFFF; }
html, body { color: var(--ds-text); }

/* 顶部栏透明 + 隐藏默认菜单，减少干扰 */
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* 标题区 */
h1 { font-weight: 700; letter-spacing: -0.5px; color: var(--ds-text); }
h2, h3 { color: var(--ds-text); }

/* 侧边栏：浅灰底 + 细分隔线 */
[data-testid="stSidebar"] {
  background: #FAFBFC;
  border-right: 1px solid var(--ds-border);
}

/* 表单卡片：白底圆角 + 极淡阴影 */
[data-testid="stForm"] {
  background: #FFFFFF;
  border: 1px solid var(--ds-border);
  border-radius: 16px;
  box-shadow: 0 2px 12px rgba(17, 24, 39, 0.04);
  padding: 20px 20px 10px 20px;
}

/* 主按钮：DeepSeek 蓝 */
[data-testid="stFormSubmitButton"] button {
  background: var(--ds-blue);
  color: #FFFFFF;
  border: none;
  border-radius: 10px;
  font-weight: 600;
  transition: background 0.15s ease;
}
[data-testid="stFormSubmitButton"] button:hover {
  background: var(--ds-blue-hover);
  color: #FFFFFF;
}

/* 标签页：选中态蓝色下划线 */
[data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--ds-border); }
[data-baseweb="tab"] { color: var(--ds-text-2); font-weight: 500; }
[data-baseweb="tab"][aria-selected="true"] { color: var(--ds-blue); font-weight: 600; }
[data-baseweb="tab-highlight"] { background: var(--ds-blue) !important; height: 2px; }

/* 输入框圆角 */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-baseweb="select"] > div { border-radius: 10px !important; }

/* 指标：数值用品牌蓝 */
[data-testid="stMetricLabel"] { color: var(--ds-text-2); }
[data-testid="stMetricValue"] { color: var(--ds-blue); font-weight: 700; }

/* 侧边栏在线状态：淡蓝底 */
[data-testid="stSidebar"] [data-testid="stAlert"] {
  background: var(--ds-blue-soft);
  border: 1px solid #D6E0FF;
  border-radius: 12px;
}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)


def load_preset():
    for k, v in PRESETS[st.session_state["preset"]].items():
        if k == "EDUCATION":
            v = EDU_CODE_TO_LABEL[v]  # 预设存的是原始编码，界面下拉用中文档位
        st.session_state[k] = v


# 首次加载时先写入默认值（高风险示例）
for k, v in PRESETS[list(PRESETS)[0]].items():
    if k not in st.session_state:
        st.session_state[k] = EDU_CODE_TO_LABEL[v] if k == "EDUCATION" else v

# ---------- 侧边栏 ----------
with st.sidebar:
    st.header("设置")
    st.selectbox("选择示例样本", list(PRESETS.keys()), key="preset", on_change=load_preset)

    try:
        model_name = type(checkpoint["model"]).__name__
        st.success(
            f"模型已就绪 · {model_name}\n"
            f"阈值 {checkpoint['threshold']} · {len(checkpoint['features'])} 特征"
        )
    except Exception:
        st.error("模型检查点加载失败\n请确认 data/model_checkpoint.joblib 存在")

    st.divider()
    st.caption(
        "判定结论仅来自模型概率与阈值 0.30；\n"
        "AI 只做摘要转写，不参与判定；\n"
        "SHAP 反映模型行为，不等同业务因果。"
    )

# ---------- 主界面 ----------
st.title("信用卡违约风险预测")
st.caption("输入客户信息 → 模型给出违约概率 → SHAP 解释因子 → AI 生成风险摘要")

left, right = st.columns([1.05, 1.2], gap="large")

with left:
    with st.form("customer_form"):
        st.subheader("客户信息")
        tab1, tab2, tab3, tab4 = st.tabs(["基本信息", "还款状态", "近6月账单", "近6月还款"])

        with tab1:
            c1, c2 = st.columns(2)
            c1.number_input(cn_name("LIMIT_BAL"), min_value=0, max_value=10_000_000, step=1000, key="LIMIT_BAL")
            c2.number_input(cn_name("AGE"), min_value=18, max_value=100, step=1, key="AGE")
            c1.selectbox(cn_name("SEX"), [1, 2], format_func=lambda x: {1: "男", 2: "女"}[x], key="SEX")
            c2.selectbox(cn_name("MARRIAGE"), [1, 2, 3], format_func=lambda x: {1: "已婚", 2: "单身", 3: "其他"}[x], key="MARRIAGE")
            # 兼容旧会话：之前存的可能是原始编码（1~4），转成中文档位
            _edu = st.session_state.get("EDUCATION")
            if _edu not in EDU_CHOICES:
                st.session_state["EDUCATION"] = EDU_CODE_TO_LABEL.get(_edu, "研究生")
            st.selectbox(cn_name("EDUCATION"), EDU_CHOICES, key="EDUCATION")
            st.caption("说明：模型训练数据仅区分 研究生 / 本科 / 高中 / 其他；博士按研究生、大专按本科层次计入")

        with tab2:
            st.caption("选择每个月的还款情况：正常还款 / 循环授信 / 逾期月数")
            r1, r2 = st.columns(2)
            r1.selectbox(cn_name("PAY_0"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_0")
            r2.selectbox(cn_name("PAY_2"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_2")
            r1.selectbox(cn_name("PAY_3"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_3")
            r2.selectbox(cn_name("PAY_4"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_4")
            r1.selectbox(cn_name("PAY_5"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_5")
            r2.selectbox(cn_name("PAY_6"), REPAY_VALUES, format_func=REPAY_CN.get, key="PAY_6")

        with tab3:
            b1, b2 = st.columns(2)
            for i in range(1, 7):
                (b1 if i % 2 else b2).number_input(
                    cn_name(f"BILL_AMT{i}"), min_value=0, max_value=100_000_000, step=1000, key=f"BILL_AMT{i}"
                )

        with tab4:
            p1, p2 = st.columns(2)
            for i in range(1, 7):
                (p1 if i % 2 else p2).number_input(
                    cn_name(f"PAY_AMT{i}"), min_value=0, max_value=100_000_000, step=1000, key=f"PAY_AMT{i}"
                )

        submitted = st.form_submit_button("开始预测", use_container_width=True, type="primary")

with right:
    st.subheader("预测结果")

    if "result" not in st.session_state:
        st.info("在左侧填写信息后点击「开始预测」")
    else:
        res = st.session_state["result"]
        prob = res["probability"]
        level = res["risk_level"]
        color = RISK_COLORS.get(level, "#555")

        m1, m2, m3 = st.columns(3)
        m1.metric("违约概率", f"{prob * 100:.2f}%")
        m2.markdown(
            f"<div style='font-size:14px;color:#666'>风险等级</div>"
            f"<div style='font-size:34px;font-weight:700;color:{color}'>{level}</div>",
            unsafe_allow_html=True,
        )
        m3.metric("模型判定", "违约" if res["is_default"] else "正常")
        st.caption(f"判定规则：违约概率 ≥ 阈值 {res['threshold']} 判为违约")

        st.divider()
        st.markdown("**主要风险因子（SHAP）**")
        factors = res.get("top_factors") or []
        if not factors:
            st.caption("暂无可用因子")
        else:
            max_abs = max(abs(f["shap_value"]) for f in factors) or 1
            for f in factors:
                width = int(abs(f["shap_value"]) / max_abs * 100)
                bar_color = "#E5484D" if f["shap_value"] > 0 else "#30A46C"
                sign = "+" if f["shap_value"] > 0 else ""
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:10px;margin:4px 0'>"
                    f"<div style='width:200px;font-size:14px'>{cn_name(f['feature'])} "
                    f"<span style='color:#999;font-size:11px'>{f['feature']}</span></div>"
                    f"<div style='flex:1;background:#f0f0f0;border-radius:4px;height:18px'>"
                    f"<div style='width:{width}%;background:{bar_color};height:18px;border-radius:4px'></div>"
                    f"</div>"
                    f"<div style='width:80px;font-size:13px;text-align:right'>{sign}{f['shap_value']}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            st.caption("红色 = 推高违约风险，绿色 = 降低违约风险；条形长度按绝对值比例绘制")

        st.divider()
        src_badge = "AI 生成" if res["summary_source"] == "llm" else "模板降级"
        st.markdown(f"**风险摘要** · <span style='color:#888;font-size:13px'>{src_badge}</span>",
                    unsafe_allow_html=True)

        st.markdown("**原因**")
        for i, r in enumerate(res["reasons"], 1):
            st.markdown(f"{i}. {r}")
        st.markdown("**建议**")
        for s in res["suggestions"]:
            st.markdown(f"- {s}")

        usage = res.get("usage", {})
        st.caption(
            f"Token 用量：{usage.get('total_tokens', 0)}"
            f"（输入 {usage.get('prompt_tokens', 0)} / 输出 {usage.get('completion_tokens', 0)}） · "
            f"耗时 {res.get('latency_ms', 0)} ms"
        )

# ---------- 提交处理 ----------
if submitted:
    payload = {k: st.session_state[k] for k in [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]}
    payload["EDUCATION"] = EDU_VALUE[st.session_state["EDUCATION"]]  # 中文档位 → 原始编码
    try:
        with st.spinner("正在预测并生成摘要..."):
            st.session_state["result"] = run_summary(payload)
        st.rerun()
    except Exception as e:
        st.error(f"发生错误：{type(e).__name__}: {e}")