"""Common data loading and statistics for the baseline scripts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from sklearn.metrics import roc_auc_score, roc_curve


def get_args(title, model=None, judge=False):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--member", type=Path, required=True)
    parser.add_argument("--nonmember", type=Path, required=True)
    if model:
        parser.add_argument("--model", default=model, help=f"Model directory or ID (default {model})")
    if judge:
        parser.add_argument("--model", required=True, help="Local Llama-3.1-8B-Instruct directory")
        parser.add_argument("--output", type=Path, required=True, help="Destination CSV")
    args = parser.parse_args()
    if judge and (args.output.suffix.lower() != ".csv" or args.output.resolve() in {
        args.member.resolve(), args.nonmember.resolve()
    }):
        parser.error("Choose a separate CSV output file.")
    return args


def read_class(path, label):
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    if "Reasoning_Path_1" not in frame and "Reasoning_path_1" in frame:
        frame = frame.rename(columns={"Reasoning_path_1": "Reasoning_Path_1"})
    if "Reasoning_Path_1" not in frame:
        raise ValueError("Both inputs must contain Reasoning_Path_1.")
    return frame.assign(Label=label)


def load(args):
    return pd.concat([read_class(args.member, 1), read_class(args.nonmember, 0)], ignore_index=True)


def document_means(data, metric):
    if "ID" not in data or data["ID"].isna().any():
        raise ValueError("Document evaluation requires ID on every row.")
    return data.groupby(["ID", "Label"])[metric].mean().reset_index()


def statistics(raw, labels, *, positive, impute=False):
    score = raw.copy() if positive else -raw
    if impute and score.isna().any():
        # Legacy behavior. Explicitly report label-based imputation.
        print(f"Warning: imputing {score.isna().sum()} scores with label-specific means.")
        score = score.fillna(score.groupby(labels).transform("mean"))
    if not np.isfinite(score).all() or set(labels) != {0, 1}:
        raise ValueError("Evaluation requires finite scores and both membership classes.")
    fpr, tpr, _ = roc_curve(labels, score)
    member = raw[labels == 1].dropna()
    nonmember = raw[labels == 0].dropna()
    _, p = ttest_ind(member, nonmember, equal_var=False)
    std = np.sqrt((member.var(ddof=1) + nonmember.var(ddof=1)) / 2)
    diff = nonmember.mean() - member.mean()
    return {
        "AUC": roc_auc_score(labels, score),
        "MaxBalAcc": np.max((tpr + (1 - fpr)) / 2),
        "TPR@5%FPR": np.interp(0.05, fpr, tpr),
        "p_value": f"{p:.3e}" if pd.notnull(p) else "NaN",
        "Cohen_d": diff / std if std > 0 else np.nan,
        "Member_Mean": member.mean(),
        "NonMember_Mean": nonmember.mean(),
    }


def show(values):
    print(pd.DataFrame([values]).round(3).to_string(index=False))
