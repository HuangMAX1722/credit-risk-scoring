# Day12｜评测集、成本记录、pytest 与云端部署
日期：2026-12-19

## 今日目标
按计划完成 D12：20 条评测样本、延迟与 Token 成本记录、pytest 单元测试、失败案例整理；额外任务：把 Streamlit 演示网站部署到公网，朋友可以直接访问。

## 完成内容

### 1. 评测样本与口径
- 新建 `src/make_eval_samples.py` → `data/eval_samples.csv`（20 行）：
  - 来源：测试集 6000 行（`train_test_split(test_size=0.2, stratify=y, random_state=42)`，违约率 22.12%）；
  - 抽样：按最终模型的预测概率分层，固定随机种子 42，不按真实标签挑样、不修改特征值；
  - 构成：低风险（<0.30）8 条、中风险（0.30~0.50）7 条、高风险（≥0.50）5 条；阈值两侧最接近 0.30 的各 1 条作为边界样本（S01 概率 0.3001、S15 概率 0.2997）。

### 2. 评测执行与结果
- 新建 `src/evaluate.py` → `data/eval_results.csv`、`docs/evaluation.md`：逐条走完整链路（模型预测 → SHAP 因子 → 大模型摘要），延迟分「仅模型」和「端到端」两项记录。

| 项目 | 实测结果 |
|---|---|
| 判定正确 | 16/20（80%，小样本体验参考，不代表总体指标） |
| 混淆矩阵（阈值 0.30） | TN=6，FP=2，FN=2，TP=10 |
| 仅模型耗时 | 均值 3.5 ms，最大 31 ms |
| 大模型摘要耗时 | 均值 763 ms，最大 1432 ms |
| 端到端耗时 | 均值 0.81 s，最大 1.70 s |
| Token 合计 | 输入 7252、输出 1521、总计 8773（平均每条 439） |
| 摘要来源 | llm 20 条，template 降级 0 条，链路异常 0 条 |
| 成本估算 | 20 条合计约 0.019 元，平均单次约 0.00095 元（≈0.1 分） |

- 成本公式（保守按输入缓存全部未命中）：`输入tokens/1,000,000 × 2 + 输出tokens/1,000,000 × 3`，单价来源 DeepSeek 官方价格页（查询日期 2026-12-19）。

### 3. 失败案例（写入 docs/evaluation.md，未剔除）
- S15（边界漏判）：真实违约，概率 0.2997 略低于阈值 0.30 被判「正常」→ 阈值 0.30 仍会漏掉特征不极端的违约客户，业务侧应纳入人工复核，不为单条样本改阈值。
- S17（假阳性）：真实正常，概率 0.6943 判违约 → 阈值偏低带来的误报成本，可比较 0.35/0.40 的精确率-召回率权衡。
- S03（假阳性）：真实正常，概率 0.3392 判违约。
- 大模型降级（受控验证，非自然失败）：`use_llm=False` 模拟调用失败，正确回退模板，`summary_source=template`，usage 全 0。

### 4. pytest 单元测试
- 新建 `tests/conftest.py`、`tests/test_predict.py`、`tests/test_api.py`、`pytest.ini`（`testpaths = tests`，避免 pytest 误收集 `src/test_*.py` 脚本）。
- 共 13 个测试全部通过：特征缺失/多余报错、特征顺序不影响结果、概率范围与 0.6783 一致、阈值判定边界、衍生特征计算、风险等级边界、摘要降级、`/health`、`/predict`、非法类型 422、`/summary` 返回结构。
- 依赖补充：`pytest==9.2.0` 写入 requirements.txt。

### 5. 云端部署（Streamlit Community Cloud，免费）
- 问题：原界面通过 HTTP 调用本机 `http://127.0.0.1:8000/summary`，云端无法访问本机；`model_checkpoint.joblib` 被 .gitignore 忽略没进仓库；DeepSeek Key 不能放代码里。
- 改造：
  - 新建 `src/service.py` 共享业务层（`to_record` / `local_factors` / `run_summary`），FastAPI、Streamlit、评测脚本共用同一份「预测 → SHAP → 摘要」逻辑；
  - `src/api.py` 改为委托 service，接口与返回值不变；
  - `app/app.py` 去掉 requests 调用，直接调用 `service.run_summary`，并从 `st.secrets` 读取 `DEEPSEEK_API_KEY`（本地仍读 .env，两边兼容）；侧边栏状态改为本地检查点信息；
  - `.gitignore` 放行 `data/model_checkpoint.joblib`（约 205 KB）与 `data/eval_samples.csv`、`data/eval_results.csv`。
- 本地验证：Streamlit AppTest 点击「开始预测」无异常，返回 67.83% / 高风险 / 违约；本地只需 `streamlit run app/app.py`，不必再启动 uvicorn。
- 部署步骤：提交推送 → share.streamlit.io 用 GitHub 登录 → Create app（仓库 HuangMAX1722/credit-risk-scoring，分支 main，入口 app/app.py）→ Advanced settings 的 Secrets 填 `DEEPSEEK_API_KEY` → Deploy。
- 部署成功地址：**https://credit-risk-scoring-max.streamlit.app**
- 线上验证（截图）：模型已就绪 · HistGradientBoostingClassifier 阈值 0.3 · 23 特征；高风险示例 67.83% / 高风险 / 违约；SHAP 前三 PAY_0 +1.5756、BILL_AMT1 +0.2647、PAY_2 +0.2375；风险摘要标记「AI 生成」，说明云端 Secrets 读取成功。

## 关键结论
- 评测集要「按预测分层 + 固定种子 + 保留错判」，否则评测失去意义；20 条只能看体验和成本，总体效果以 6000 条测试集指标为准。
- 延迟必须区分「仅模型（毫秒级）」和「端到端（含大模型等待，秒级）」，只报前者会低估真实体验。
- 共享业务层让 API、界面、脚本口径一致，也顺手解决了云端无法访问 localhost 的问题：云端部署本质是把「依赖本机服务」改成「页面内直接调用」。
- 免费版限制：12 小时无访问会休眠；公网链接任何人都能触发 DeepSeek 调用（约 0.1 分/次，走自己的余额），应在 DeepSeek 后台设用量上限；Key 失效时页面自动降级模板摘要，不白屏。

## 遇到的问题与处理
1. 第一次生成评测样本只有 18 条且 `is_boundary` 全为 0：一是各层计数 7+6+5 合计只有 18，二是 `reset_index` 后拿新索引去比对原始边界索引；改为 8+7+5 并用行号 `row_index` 标记边界后正确输出 20 条。
2. `pytest -q` 默认会收集 `src/test_predict.py`、`src/test_llm.py`（后者 import 时会真的调大模型），用 `pytest.ini` 限定只收集 `tests/`。
3. 评测脚本把 `run_summary` 与本机 API 分开：直接调用共享层，省去起 uvicorn 和端口占用，口径与线上完全一致。

## 产出文件
- src/make_eval_samples.py（新建）
- src/evaluate.py（新建）
- src/service.py（新建）
- src/api.py（改为委托 service）
- app/app.py（改为本地调用 + 读取 Streamlit Secrets）
- tests/conftest.py、tests/test_predict.py、tests/test_api.py、pytest.ini（新建）
- docs/evaluation.md（新建）
- data/eval_samples.csv、data/eval_results.csv（纳入版本管理）
- .gitignore（放行模型检查点与评测 CSV）
- requirements.txt（新增 pytest）

## 明日计划（D13）
README 定稿（补运行步骤、云端链接、数据集引用与局限）→ 90 秒演示录屏（或高质量截图兜底）→ 打 v1.0 标签。