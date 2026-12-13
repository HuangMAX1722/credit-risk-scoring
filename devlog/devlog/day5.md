# Day5｜特征重要性筛选 + HGB 模型调参
日期：2026-12-12

## 今日目标
基于 Day4 的特征工程结果，用置换重要性识别关键特征、剔除冗余噪声，再对 HGB 关键超参数做分组对比，选出稳定、泛化好的最终模型。

## 课程学习要点
1. **feature_importances_ 的局限**：HistGradientBoostingClassifier 不提供该属性，随机森林、XGBoost、LightGBM 才自带。
2. **置换重要性（permutation importance）**：训练好模型后，逐列随机打乱，观察验证集 AUC 下降幅度；下降越多说明特征越重要。模型无关、可解释，重要性为负表示该特征打乱后效果反而变好，属于噪声。
3. **HGB 关键超参数**：
   - `max_iter`：树的数量，太少欠拟合，太多易过拟合
   - `max_depth`：单棵树深度，控制复杂度
   - `max_leaf_nodes`：每棵树叶子节点数，和深度一起限制树生长
4. **选参原则**：信贷场景优先看 PR-AUC，同时看交叉验证标准差，选指标高且波动小的配置，避免只追求 AUC 导致过拟合。

## 课程笔记
>>HGB是什么？
HGB（HistGradientBoosting）是 sklearn 提供的梯度提升树模型，适合大规模数据，支持分类和回归任务。相比传统 GBDT，HGB 使用直方图算法加速训练，内存占用更低。
>>何时用?
数据量较大、表格数据、有缺失值、想留在 sklearn 生态内
对比：LightGBM / XGBoost 更适合超大规模数据，但需单独安装

## 实验结果
置换重要性 Top5：PAY_0（0.0881）、LIMIT_BAL（0.0229）、BILL_AMT1（0.0122）、PAY_AMT2（0.0057）、total_bill（0.0051）。

剔除特征（重要性≈0 或为负）：PAY_AMT6、bill_avg、pay_avg、PAY_AMT5、PAY_AMT4。

参数对比（5 折）：
| max_iter | depth | leaf_nodes | AUC | PR-AUC |
| 100 | 3 | 15 | 0.7824 | 0.5556 |
| 200 | 5 | 31 | 0.7830 | 0.5582 |
| 300 | None | 31 | 0.7830 | 0.5562 |
| 300 | 4 | 20 | 0.7831 | 0.5582 |

选定最优参数：max_iter=200, max_depth=5, max_leaf_nodes=31。

## 最终模型指标（分层 5 折）
- AUC：0.7830（std 0.0060）
- PR-AUC：0.5582（std 0.0058）
- 保留特征 23 个。

## 分析与猜想
1. 历史还款状态 PAY_0 是最强风险信号，符合信贷业务直觉；授信额度、近期账单次之。
2. 四组参数 AUC 差异很小，说明模型在这份数据上已接近性能上限；加树加深后波动变大，存在过拟合风险，故选择较简洁的配置。
3. 筛选后特征更精简，泛化指标未受损；后续可尝试 LightGBM/XGBoost、类别不平衡处理（如阈值调整、SMOTE）进一步提升对违约样本的召回。

## 产出文件
- notebooks/tuning.ipynb：特征重要性筛选 + 调参对比 notebook
- data/final_model_result.json：最终模型参数、交叉验证指标、保留/剔除特征

## 明日计划（Day6）
模型评估深化：混淆矩阵、ROC/PR 曲线、阈值选择与业务口径评估，整理项目 README 与结果可视化。
