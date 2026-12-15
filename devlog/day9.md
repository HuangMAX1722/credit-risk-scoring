# Day9｜FastAPI 服务化：预测 / 健康检查 / 归因接口
日期：2026-12-15

## 今日目标
将 D8 的 predict_one 封装为 HTTP 服务，提供健康检查、单条预测、SHAP 归因三个接口，验证服务化前后模型行为一致。

## 完成内容
1. 依赖接入：fastapi 0.165.2、uvicorn 0.56.0、shap 0.54.1，写入 requirements.txt。
2. 新建 `src/api.py`：
   - `Customer` Pydantic 模型定义 23 个原始字段；衍生特征由服务端计算，调用方无需复刻；
   - 启动自检：模型所需特征必须能从原始字段或衍生计算得到，否则启动即失败；
   - `GET /health`：返回模型名、特征数（23）、决策阈值（0.3）；
   - `POST /predict`：返回违约概率、是否违约、所用阈值；
   - `POST /explain`：SHAP 局部归因 Top3，带方向（推高/降低风险）；SHAP 不可用时降级为全局 Top5，并在 explanation_type 标明口径。
3. 接口验证：
   - `/health` 200，n_features=23，threshold=0.3；
   - 第一条样本 `/predict` 返回 probability 0.6783、is_default=true，与 D8 终端结果一致；
   - `/explain` 返回 local_shap：PAY_0（1.5756）、BILL_AMT1（0.2647）、PAY_2（0.2375），均推高风险，与 Day7 全局结论一致。

## 关键结论
- 服务封装不能改变模型行为：API 概率必须与离线预测一致，这是服务化的核心验收点。
- 衍生特征计算只保留在服务端一份，避免各调用方各写一套导致特征漂移。
- 解释接口必须标明口径：local_shap 是单条归因，global_fallback 是全局重要性；SHAP 反映模型行为，不等同业务因果。
- 参数类型错误由 Pydantic 在入口拦截（422），不进入模型。

## 遇到的问题与处理
1. Swagger 页面白屏：后端 /openapi.json 正常，是 CDN 静态资源被拦，加速器加载后恢复。
2. 服务启动目录问题：沿用 D8 的 Path(__file__) 定位，接口路径不依赖启动目录。

## 产出文件
- src/api.py
- requirements.txt（追加 fastapi/uvicorn/shap）

## 明日计划（D10）
接入大模型风控摘要：prompt.py 构造结构化提示词，密钥放 .env 不入库，输出 risk_level/reasons/suggestions，失败降级模板，记录 Token 成本。
