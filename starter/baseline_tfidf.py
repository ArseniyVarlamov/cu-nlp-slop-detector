import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

MAX_CHARS = 10000


def train(public_path, model_path):
    df = pd.read_parquet(public_path)
    tr, dv = train_test_split(np.arange(len(df)), test_size=0.2, random_state=0, stratify=df.label)
    pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=300000,
                                         sublinear_tf=True, min_df=3),
                         LogisticRegression(C=4, max_iter=2000, class_weight="balanced"))
    pipe.fit(df.text.str[:MAX_CHARS].iloc[tr], df.label.iloc[tr])
    s = pipe.decision_function(df.text.str[:MAX_CHARS].iloc[dv])
    y = df.label.iloc[dv].values
    qs = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    thr = float(qs[int(np.argmax([f1_score(y, s >= t) for t in qs]))])
    pipe.fit(df.text.str[:MAX_CHARS], df.label)
    pickle.dump({"pipe": pipe, "threshold": thr}, open(model_path, "wb"))
    print(json.dumps({"threshold": thr}))


def predict(model_path, inp, out):
    m = pickle.load(open(model_path, "rb"))
    df = pd.read_json(inp, lines=True, dtype={"id": str})
    s = m["pipe"].decision_function(df.text.str[:MAX_CHARS])
    pd.DataFrame({"id": df.id, "score": s, "pred": (s >= m["threshold"]).astype(int)}).to_csv(out, index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--public", required=True)
    t.add_argument("--model", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.public, a.model)
    else:
        predict(a.model, a.input, a.output)


if __name__ == "__main__":
    main()
