# 信贷违约风险评分（Credit Risk Scoring）

基于公开信用卡客户数据集，构建二分类模型预测客户下月是否违约，覆盖数据探索、特征工程、模型训练调参到评估可视化的完整机器学习流程。仅用于方法验证，不作为正式风控上线系统。

## 数据集
- 来源：UCI Default of Credit Card Clients
- 规模：30000 条样本，23 个特征
- 标签：`default.payment.next.month`（1=违约，0=正常），违约占比约 22.1%，属于类别不平衡数据

## 建模流程
1. 数据加载与清洗（`src/load_data.py`）
2. EDA 探索性分析（`notebooks/EDA.ipynb`）
3. 基线模型：逻辑回归 + HistGradientBoosting（`src/train.py`）
4. 特征工程 + 分层 5 折交叉验证（`notebooks/feature_eng.ipynb`）
5. 置换重要性特征筛选 + 超参数对比调参（`notebooks/tuning.ipynb`）
6. 模型评估：ROC/PR 曲线、混淆矩阵、阈值选择（`notebooks/evaluation.ipynb`）

## 最终模型与指标
模型：`HistGradientBoostingClassifier`，参数 `max_iter=200, max_depth=5, max_leaf_nodes=31`。

- 分层 5 折交叉验证：AUC 0.7830（std 0.0060），PR-AUC 0.5582（std 0.0058）
- 留出测试集：AUC 0.7798，PR-AUC 0.5543
- 决策阈值 0.30：精确率 0.5367，召回率 0.5396

## 目录结构

src/          数据加载、基线训练脚本
notebooks/    EDA、特征工程、调参、评估 notebook
notebooks/figures/  评估与分析图表
data/         原始数据、处理后特征/标签、各阶段结果 json
devlog/       每日学习日志
​```
## 复现步骤
1. 创建虚拟环境并安装依赖：pip install -r requirements.txt
2. 原始数据放到 data/raw/
3. 运行 python src/load_data.py 生成 features.csv、label.csv
4. 按顺序运行 notebooks/ 下的四个 notebook

## 关键结论
- 最强风险特征：PAY_0（最近一期还款状态）、LIMIT_BAL（授信额度）、BILL_AMT1（近期账单）
- 不平衡数据以 PR-AUC 为主要参考指标，决策阈值按业务成本（漏放坏账 vs 误拒好客户）权衡选择
- 不足与改进方向：可尝试 LightGBM/XGBoost 对比、类别不平衡处理（SMOTE / 类别权重）、构造更多业务衍生特征

## 主要结果文件
- data/metrics_baseline.json：基线模型指标
- data/cv_result.json：特征工程后 5 折交叉验证结果
- data/final_model_result.json：最终模型参数、交叉验证指标、保留/剔除特征
- data/evaluation_result.json：测试集指标、阈值扫描表