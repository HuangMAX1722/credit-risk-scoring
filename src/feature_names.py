"""字段英文代码 → 中文业务名称的统一映射（界面展示与 prompt 共用）。"""

FEATURE_CN = {
    "LIMIT_BAL": "授信额度（元）",
    "SEX": "性别",
    "EDUCATION": "教育程度",
    "MARRIAGE": "婚姻状况",
    "AGE": "年龄",

    "PAY_0": "近1月还款状态",
    "PAY_2": "近2月还款状态",
    "PAY_3": "近3月还款状态",
    "PAY_4": "近4月还款状态",
    "PAY_5": "近5月还款状态",
    "PAY_6": "近6月还款状态",

    "BILL_AMT1": "近1月账单金额（元）",
    "BILL_AMT2": "近2月账单金额（元）",
    "BILL_AMT3": "近3月账单金额（元）",
    "BILL_AMT4": "近4月账单金额（元）",
    "BILL_AMT5": "近5月账单金额（元）",
    "BILL_AMT6": "近6月账单金额（元）",

    "PAY_AMT1": "近1月还款金额（元）",
    "PAY_AMT2": "近2月还款金额（元）",
    "PAY_AMT3": "近3月还款金额（元）",
    "PAY_AMT4": "近4月还款金额（元）",
    "PAY_AMT5": "近5月还款金额（元）",
    "PAY_AMT6": "近6月还款金额（元）",
}


def cn_name(feature: str) -> str:
    """返回字段中文名；未知字段原样返回。"""
    return FEATURE_CN.get(feature, feature)