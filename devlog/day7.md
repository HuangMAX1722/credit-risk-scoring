# Day7｜项目收尾：SHAP 解释、文档补齐与 v0.1 里程碑
日期：2026-12-12

## 今日目标
对照两周计划书补齐第一周缺口：清理冗余代码、完成 SHAP 可解释性分析、补齐模型对比/数据发现/阈值决策/面试问答文档，并打 v0.1 版本标签。

## 完成内容
1. 清理 `src/train.py` 中重复粘贴的代码块，复跑基线结果与 Day3 一致：LR AUC 0.7081 / PR-AUC 0.4904，HGB AUC 0.7809 / PR-AUC 0.5557。
2. SHAP 可解释性（`notebooks/shap_report.ipynb`）：
   - 全局重要性图 `figures/shap_global.png`；
   - 高风险样本瀑布图 `figures/shap_waterfall.png`；
   - 导出 Top5 风险因子到 `data/shap_top5.json`。
3. 补齐文档：
   - `docs/findings.md`：EDA 三条数据发现，相关性非因果；
   - `docs/model_comparison.md`：五组模型指标对比与选择理由；
   - `docs/threshold_decision.md`：阈值扫描、0.30 决策结论与边界说明；
   - `docs/interview_qa.md`：10 个高频面试问答。
4. 铺平 docs 双层目录，提交并打标签 `v0.1`。

## 关键结论
- 最强风险特征：`PAY_0`（近期还款状态），其次 `LIMIT_BAL`、`BILL_AMT1`；衍生特征 total_pay、pay_bill_ratio 被模型采纳。
- SHAP 解释的是模型行为，不等于真实业务因果，不能表述为"逾期导致违约"。
- 阈值 0.30：精确率 0.5367，召回率 0.5396，兼顾抓违约与误拒。

## 遇到的问题与处理
1. HGB 不提供 `feature_importances_`，改用置换重要性 + SHAP 解释。
2. SHAP 瀑布图因 `expected_value` 为数组报 TypeError，取标量后正常。
3. numpy 类型不能直接 json 序列化，导出 Top5 时转为原生 float。

## 产出文件
- notebooks/shap_report.ipynb
- notebooks/figures/shap_global.png、shap_waterfall.png
- data/shap_top5.json
- docs/findings.md、model_comparison.md、threshold_decision.md、interview_qa.md

## 明日计划（第二周 D8）
模型持久化与纯预测函数：joblib 保存模型检查点（含特征顺序与阈值），实现确定性 predict_one 预测入口。
