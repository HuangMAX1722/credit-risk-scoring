# Day10｜接入大模型生成风控摘要
日期：2026-12-15

## 今日目标
在已确定模型判定结论的基础上，接入大模型把概率与 SHAP 因子转写成业务摘要，同时保证密钥安全、输出结构化、失败可降级、成本可计量。

## 完成内容
1. 密钥管理：
   - 新建 `.env` 存 DeepSeek Key，`.gitignore` 增加 `.env` 规则，`.env.example` 只留变量名不入密钥；
   - 首次配置时 .env 被误建为文件夹（`.env/.env` 嵌套），已重建为根目录文件。
2. 依赖：openai 3.69.1、python-dotenv 1.2.4，写入 requirements.txt。
3. `src/prompt.py`：
   - `risk_level_of()`：风险等级由概率区间决定（≥0.50 高、≥0.30 中、其余低），保证可复现，不交给大模型判断；
   - `build_user_prompt()`：把已确定的概率、阈值、判定结果与 SHAP 因子写入提示词，明确禁止改变结论、禁止编造特征；
   - `summarize_risk()`：调用 deepseek-chat，`response_format=json_object` 强制结构化输出，解析后校验字段数量，不足即抛异常走降级；
   - 降级：异常时用模板生成摘要，`summary_source` 标记为 template，并记录 fallback_reason；
   - 计量：每次返回 prompt/completion/total tokens 与 latency_ms。
4. `src/api.py` 新增 `POST /summary`：
   - 一次请求返回预测概率、判定、风险等级、SHAP 因子、摘要、token 用量与耗时；
   - SHAP TreeExplainer 改为模块级缓存，避免每个请求重建。

## 实测结果
- 主路径（use_llm=True）：summary_source=llm，reasons 三条对应传入的 PAY_0/BILL_AMT1/PAY_2，未编造其他特征；usage 约 395~399 tokens，latency 约 1.07 秒。
- 降级路径（use_llm=False）：summary_source=template，usage 全 0，latency_ms=0，模板文案正常输出。
- `/summary` 接口：probability 0.6783 与离线一致，risk_level=高风险，summary_source=llm。

## 关键结论
- 判定权在模型：是否违约只看 predict_one 的概率与 0.30 阈值，大模型只做文字转写，不参与判定。
- 风险等级用规则映射而非模型生成，避免出现"概率 0.68 却判中风险"的自相矛盾。
- 结构化输出必须做字段校验，残缺响应按失败处理，不能返回半成品。
- 单次摘要约 400 tokens、1 秒左右，按 DeepSeek 当前单价折算单次成本不足 1 分钱。

## 遇到的问题与处理
1. API Key 曾以明文截图外发，已吊销重建，后续不再展示真实密钥。
2. `.env` 被建成文件夹导致配置读取失败，改为根目录文件。
3. `from prompt import summarize_risk` 写在 `sys.path.insert` 之前，导致服务启动失败、/docs 打不开；调整为先追加路径再导入。
4. 修改测试脚本后未保存即运行，看到的仍是旧结果，提醒自己改完先 Ctrl+S。

## 产出文件
- src/prompt.py
- src/test_llm.py
- src/api.py（新增 /summary）
- .env.example、.gitignore（新增 .env、.vscode/）
- requirements.txt（新增 openai、python-dotenv 等）

## 明日计划（D11）
Streamlit 演示界面：接入 /predict 与 /summary，展示概率、风险等级、SHAP 图与摘要，做出一条可录屏的完整演示路径。
