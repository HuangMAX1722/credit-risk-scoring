# Day8｜模型持久化与纯预测函数
日期：2026-12-14

## 今日目标
把第一周训练好的最优 HGB 模型连同特征顺序、决策阈值打包成检查点，提供一个确定性的纯预测函数 predict_one，供后续 FastAPI 服务与 Streamlit 界面复用。

## 完成内容
1. 检查点持久化（`src/save_ckpt.py`）：
   - 复刻 Day4 五个衍生特征，读取 `final_model_result.json` 中的 23 个筛选特征与最优参数；
   - 用最优参数训练最终 HistGradientBoostingClassifier；
   - 将 model / features / threshold / best_params 打包存入 `data/model_checkpoint.joblib`。
2. 纯预测函数（`src/predict.py`）：
   - `predict_one(record: dict) -> dict`：先校验特征集合（缺失/多余抛 ValueError），再按检查点特征顺序重排，输出违约概率、是否违约与所用阈值；
   - 路径基于脚本位置定位（Path），不受启动目录影响。
3. 一致性与错误兜底测试（`src/test_predict.py`）：
   - 用 features.csv 第一条构造输入，predict_one 概率与直接调用模型概率一致（0.6783）；
   - 反例：删除 `PAY_0` 后触发 ValueError，入口拦截，不静默输出错误结果。

## 关键结论
- 检查点必须连同特征顺序、阈值一起持久化：只存模型会导致推理时特征错位；阈值不存会迫使上层硬编码。
- 对外接口拿到原始数据后，先按检查点 features 过滤再喂模型；函数内的集合校验是最后一道防线。
- 预测判定只来自模型概率与阈值（0.30），不引入额外规则。

## 遇到的问题与处理
1. 在 src 目录启动导致相对路径找不到 joblib，改用 Path(__file__) 定位项目根目录。
2. 测试记录带入 5 个已剔除特征（PAY_AMT4/5/6、bill_avg、pay_avg）被校验拦截，先按检查点 features 过滤再传入。
3. numpy 概率值转原生 float，避免序列化问题。

## 产出文件
- src/save_ckpt.py
- src/predict.py
- src/test_predict.py
- data/model_checkpoint.joblib（本地检查点，已被 .gitignore 忽略，不入库）

## 明日计划（D9）
搭建 FastAPI 服务：/health 健康检查、/predict 单条预测、/explain 特征说明，uvicorn 启动并打开 /docs 截图。
