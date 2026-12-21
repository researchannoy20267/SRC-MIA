"""Evidence aggregation shared by both evaluation levels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve


FIELDS = ["MeanConf_Score", "PCR_Score", "Mean_PCR_Score"]
LABELS = ["MeanEvid", "PeakEvid", "SRC-MIA (MPE)"]


def safe_load_scores(x):
    if isinstance(x, list):
        return [float(v) for v in x]
    try:
        scores = json.loads(x)
        if not isinstance(scores, list):
            return []
        return [float(v) for v in scores]
    except Exception:
        return []


def compute_meanconf(scores):
    if scores is None or len(scores) == 0:
        return 0.0
    return float(np.mean(scores))


def compute_pcr(scores):
    if scores is None or len(scores) == 0:
        return 0.0
    return float(np.max(scores))


def t_conorm_fusion(x, y):
    return float(x + y - x * y)


def load_sequences(path, document=False):
    frame = pd.read_csv(path)
    required = {"Label", "Confidence_Scores"}
    if document:
        required.add("ID")
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if set(frame["Label"]) != {0, 1}:
        raise ValueError("Expected both binary membership labels.")
    if document:
        if frame["ID"].isna().any():
            raise ValueError("Document evaluation requires a valid ID for every row.")
        if frame.groupby("ID")["Label"].nunique().gt(1).any():
            raise ValueError("A document has conflicting membership labels.")
    seq = frame["Confidence_Scores"].apply(safe_load_scores)
    if not seq.map(bool).all():
        print("Warning: empty or unparseable score lists contribute zero as in the input scripts.")
    frame["Trace_Sentence_Num"] = seq.map(len)
    frame["MeanConf_Score"] = seq.map(compute_meanconf)
    frame["PCR_Score"] = seq.map(compute_pcr)
    frame["Mean_PCR_Score"] = [
        t_conorm_fusion(x, y) for x, y in zip(frame["MeanConf_Score"], frame["PCR_Score"])
    ]
    cols = ["ID", "Label", "Confidence_Scores", "Trace_Sentence_Num"] + FIELDS
    return frame[[col for col in cols if col in frame]]


def report_performance(y_true, y_pred_scores, method_name, target_fpr=0.05, document=False):
    auc = roc_auc_score(y_true, y_pred_scores)
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_scores)
    j = np.flatnonzero(fpr <= target_fpr)[-1]
    accuracy = [accuracy_score(y_true, y_pred_scores >= t) for t in thresholds]
    best = int(np.argmax(accuracy))
    result = {
        "Method": method_name,
        "AUC": auc,
        "Best_Accuracy": accuracy[best],
        f"TPR@{int(target_fpr * 100)}%FPR": tpr[j],
        "Actual_FPR": fpr[j],
    }
    if document:
        result["Best_Threshold"] = thresholds[best]
    return result


def evaluate(frame, document=False):
    y = frame["Label"].to_numpy(dtype=int)
    return pd.DataFrame([
        report_performance(y, frame[col].to_numpy(dtype=float), label, document=document)
        for col, label in zip(FIELDS, LABELS)
    ])


def save(frame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
