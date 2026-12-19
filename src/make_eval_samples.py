"""生成 D12 评测样本集：从测试集中按固定随机种子分层抽样 20 条。

构成（按模型预测概率分层，非按真实标签挑样）：
- 低风险（概率 < 0.30）：8 条（含 1 条贴近阈值的边界样本）
- 中风险（0.30 ≤ 概率 < 0.50）：7 条（含 1 条贴近阈值的边界样本）
- 高风险（概率 ≥ 0.50）：5 条
合计 20 条，全部来自测试集真实行，不手工修改特征值。

运行：python src/make_eval_samples.py
输出：data/eval_samples.csv
"""
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from predict import checkpoint  # noqa: E402
from service import BILL_COLS, PAY_COLS, RAW_FIELDS  # noqa: E402

SEED = 42                 # 与训练/测试切分一致
SPLIT_TEST_SIZE = 0.2
THRESHOLD = checkpoint["threshold"]  # 0.30
COUNTS = {"低风险": 8, "中风险": 7, "高风险": 5}  # 其中低风险/中风险各含 1 条边界样本，合计 20
OUT_PATH = BASE_DIR / "data" / "eval_samples.csv"


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_bill"] = df[BILL_COLS].sum(axis=1)
    df["total_pay"] = df[PAY_COLS].sum(axis=1)
    df["pay_bill_ratio"] = df["total_pay"] / (df["total_bill"] + 1e-6)
    df["bill_avg"] = df[BILL_COLS].mean(axis=1)
    df["pay_avg"] = df[PAY_COLS].mean(axis=1)
    return df


def main():
    X = pd.read_csv(BASE_DIR / "data" / "features.csv")
    y = pd.read_csv(BASE_DIR / "data" / "label.csv").squeeze()

    idx = np.arange(len(X))
    _, test_idx = train_test_split(
        idx, test_size=SPLIT_TEST_SIZE, stratify=y, random_state=SEED
    )
    test_idx = np.sort(test_idx)

    X_all = add_derived(X)
    features = checkpoint["features"]
    prob = checkpoint["model"].predict_proba(X_all.loc[test_idx, features])[:, 1]

    cand = pd.DataFrame({"row_index": test_idx, "probability": prob})
    cand["true_label"] = y.loc[test_idx].values
    cand["tier"] = np.where(
        prob >= 0.50, "高风险", np.where(prob >= THRESHOLD, "中风险", "低风险")
    )

    # 1) 边界样本：阈值两侧最接近 0.30 的各 1 条
    below = cand[cand["probability"] < THRESHOLD].sort_values("probability", ascending=False).index[0]
    above = cand[cand["probability"] >= THRESHOLD].sort_values("probability").index[0]
    boundary_idx = {below, above}

    # 2) 其余按层随机补足（固定种子 42，可复现）
    rng = np.random.default_rng(SEED)
    chosen = list(boundary_idx)
    for tier, n in COUNTS.items():
        pool = cand[(cand["tier"] == tier) & (~cand.index.isin(chosen))]
        take = n - sum(1 for i in chosen if cand.loc[i, "tier"] == tier)
        if take > len(pool):
            raise RuntimeError(f"{tier} 样本不足：需要 {take} 条，候选池只有 {len(pool)} 条")
        chosen.extend(rng.choice(pool.index.to_numpy(), size=take, replace=False).tolist())

    picked = cand.loc[sorted(chosen)].sort_values(["tier", "probability"]).reset_index(drop=True)
    picked["sample_id"] = [f"S{i:02d}" for i in range(1, len(picked) + 1)]
    boundary_rows = set(cand.loc[list(boundary_idx), "row_index"])
    picked["is_boundary"] = picked["row_index"].isin(boundary_rows).astype(int)
    picked = picked.rename(columns={"tier": "pred_tier"})

    raw_part = X.loc[picked["row_index"], RAW_FIELDS].reset_index(drop=True)
    out = pd.concat(
        [picked[["sample_id", "row_index", "true_label", "pred_tier", "probability", "is_boundary"]], raw_part],
        axis=1,
    )
    out.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    print(f"测试集大小：{len(test_idx)}，违约率：{y.loc[test_idx].mean():.4f}")
    print(f"样本构成：{out['pred_tier'].value_counts().to_dict()}，边界样本 {out['is_boundary'].sum()} 条")
    print(f"已保存：{OUT_PATH}")


if __name__ == "__main__":
    main()