# Day1 项目初始化 & 数据加载
日期：2026-12-09
目标：搭建项目结构，拉取并校验信贷数据集

# 完成事项
1. 环境：Python、Git、VS Code 全部就绪，虚拟环境创建完成
2. 仓库：GitHub 仓库创建，基础文件（README、.gitignore、requirements.txt）提交
3. 数据：下载 UCI 信用卡违约数据集，放到 data/raw
4. 代码：编写 load_data.py，成功读取 xls，拆分特征与标签，校验样本数量
5. 文档：编写 data_dictionary.md 记录字段含义

# 业务假设
1. 客户历史逾期越严重，下月违约概率越高
2. 仅授信额度高不代表风险高，要结合历史还款行为综合判断

# 遇到的问题
新版 pandas 读取 xls 缺少 python-calamine 依赖，安装后解决。

# 下一步计划
Day2：EDA 探索性数据分析，查看分布、缺失、异常值
