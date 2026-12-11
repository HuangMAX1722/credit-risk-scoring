import faulthandler
faulthandler.enable()
import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

print("脚本开始运行测试", flush=True)

try:
    # 读取特征与标签
    X = pd.read_csv("data/features.csv")
    y = pd.read_csv("data/label.csv").squeeze()
    print(f"读取成功，样本数量：{X.shape[0]}，特征数量：{X.shape[1]}", flush=True)

    # 分层切分
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print("数据集切分完成", flush=True)

    feature_order = list(X.columns)
    json.dump(feature_order, open("data/feature_order.json", "w"), indent=2)

    # 逻辑回归
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")
    ).fit(Xtr, ytr)
    print("逻辑回归训练完成", flush=True)

    # HGB
    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(Xtr, ytr)
    print("HGB 训练完成", flush=True)

    metrics = {}
    for name, model in [("lr", lr), ("hgb", hgb)]:
        prob = model.predict_proba(Xte)[:, 1]
        metrics[name] = {
            "auc": round(roc_auc_score(yte, prob), 4),
            "pr_auc": round(average_precision_score(yte, prob), 4)
        }

    json.dump(metrics, open("data/metrics_baseline.json", "w"), indent=2)
    print("===== Baseline 模型评估结果 =====", flush=True)
    print(metrics, flush=True)

except Exception as e:
    print(f"\n【捕获到异常】{type(e).__name__}: {e}", flush=True)
    import traceback
    traceback.print_exc()
import faulthandler
faulthandler.enable()
import pandas as pd
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

print("脚本开始运行测试", flush=True)

try:
    # 读取特征与标签
    X = pd.read_csv("data/features.csv")
    y = pd.read_csv("data/label.csv").squeeze()
    print(f"读取成功，样本数量：{X.shape[0]}，特征数量：{X.shape[1]}", flush=True)

    # 分层切分
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print("数据集切分完成", flush=True)

    feature_order = list(X.columns)
    json.dump(feature_order, open("data/feature_order.json", "w"), indent=2)

    # 逻辑回归
    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced")
    ).fit(Xtr, ytr)
    print("逻辑回归训练完成", flush=True)

    # HGB
    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(Xtr, ytr)
    print("HGB 训练完成", flush=True)

    metrics = {}
    for name, model in [("lr", lr), ("hgb", hgb)]:
        prob = model.predict_proba(Xte)[:, 1]
        metrics[name] = {
            "auc": round(roc_auc_score(yte, prob), 4),
            "pr_auc": round(average_precision_score(yte, prob), 4)
        }

    json.dump(metrics, open("data/metrics_baseline.json", "w"), indent=2)
    print("===== Baseline 模型评估结果 =====", flush=True)
    print(metrics, flush=True)

except Exception as e:
    print(f"\n【捕获到异常】{type(e).__name__}: {e}", flush=True)
    import traceback
    traceback.print_exc()
