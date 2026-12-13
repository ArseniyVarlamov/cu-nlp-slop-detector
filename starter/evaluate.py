import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

LEN_BINS = [0, 1000, 3000, 8000, np.inf]
LEN_NAMES = ["<1k", "1k-3k", "3k-8k", ">=8k"]


def tpr_at_fpr(y, s, fpr_max):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= fpr_max].max())


def core(y, s, p):
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "tpr_at_fpr_1pct": tpr_at_fpr(y, s, 0.01),
        "f1": float(f1_score(y, p)),
        "fpr": float(p[y == 0].mean()),
        "tpr": float(p[y == 1].mean()),
    }


def by_slice(df, col):
    res = {}
    hum = df[df.label == 0]
    for k, part in df[df.label == 1].groupby(col):
        d = pd.concat([hum, part]) if col == "generator" else df[df[col] == k]
        if d.label.nunique() < 2:
            continue
        res[str(k)] = {"n": int(len(d)), "n_llm": int(d.label.sum()),
                       **core(d.label.values, d.score.values, d.pred.values)}
    return res


def bootstrap(df, n_boot, seed):
    rng = np.random.default_rng(seed)
    groups = df.group_id.unique()
    idx = df.groupby("group_id").indices
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(groups, len(groups), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        d = df.iloc[rows]
        vals.append([average_precision_score(d.label, d.score), roc_auc_score(d.label, d.score)])
    lo, hi = np.percentile(np.array(vals), [2.5, 97.5], axis=0)
    return {"pr_auc_ci95": [float(lo[0]), float(hi[0])], "roc_auc_ci95": [float(lo[1]), float(hi[1])]}


def evaluate(labels, preds, n_boot=1000, seed=0):
    preds = preds.assign(id=preds.id.astype(str))
    df = labels.merge(preds[["id", "score", "pred"]], on="id", how="left")
    missing = int(df.score.isna().sum())
    if missing:
        raise ValueError(f"{missing} ids without prediction")
    df["pred"] = df.pred.astype(int)
    if "group_id" not in df:
        df["group_id"] = df.id
    df["len_bin"] = pd.cut(df.length, LEN_BINS, labels=LEN_NAMES, right=False).astype(str)
    gen = by_slice(df, "generator")
    res = {
        "n": int(len(df)), "n_llm": int(df.label.sum()),
        **core(df.label.values, df.score.values, df.pred.values),
        "worst_generator_roc_auc": min(v["roc_auc"] for v in gen.values()),
        "by_generator": gen,
        "by_lang": by_slice(df, "lang"),
        "by_length": by_slice(df, "len_bin"),
    }
    if "generator_in_public" in df and (~df.generator_in_public).any():
        hum = df[df.label == 0]
        for name, mask in (("seen", df.generator_in_public), ("unseen", ~df.generator_in_public)):
            d = pd.concat([hum, df[(df.label == 1) & mask]])
            res[f"{name}_generators"] = {"n_llm": int(d.label.sum()),
                                         **core(d.label.values, d.score.values, d.pred.values)}
    if n_boot:
        res.update(bootstrap(df, n_boot, seed))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args()
    labels = pd.read_parquet(a.labels)
    preds = pd.read_csv(a.predictions, dtype={"id": str}) if a.predictions.endswith(".csv") else pd.read_json(a.predictions, lines=True, dtype={"id": str})
    if preds.id.duplicated().any():
        sys.exit("duplicate ids in predictions")
    res = evaluate(labels, preds, a.n_boot)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        open(a.out, "w").write(text)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("by_")}, indent=1))


if __name__ == "__main__":
    main()
