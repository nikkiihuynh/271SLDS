"""
Train one method for one seed and save the per image predictions.
"""
import argparse
import os
import sys
import numpy as py
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "experiments"))
sys.path.insert(0, here)
import baseline_cross_dataset as B
import run_experiment as E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=E.METHODS, default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ham_csv"); ap.add_argument("--ham_dirs", nargs="+")
    ap.add_argument("--bcn_gt"); ap.add_argument("--bcn_meta"); ap.add_argument("--bcn_dir")
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lambda_rank", type=float, default=0.001)
    ap.add_argument("--lambda_kl", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    data = {"ham": B.build_ham(a.ham_csv, a.ham_dirs),
            "bcn": B.build_bcn(a.bcn_gt, a.bcn_meta, a.bcn_dir)}
    splits = {k: B.lesion_split(d, seed=0) for k, d in data.items()}  # same split as all experiments
    rows = []
    for src, tgt in [("ham", "bcn"), ("bcn", "ham")]:
        tr, val, te = splits[src]
        print(f"\n=== {a.method} | train {src} | seed {a.seed}")
        B.set_seed(a.seed)
        model, _ = E.train(E.make_model(a), tr, val, a)
        for name, df in [(f"{src}_test (in-dist)", te), (f"{tgt}_full (cross)", data[tgt])]:
            y, p = B.predict(model, df, a.bs * 2, a.workers)
            out = pd.DataFrame({"image": df["path"].map(os.path.basename).values,
                                "train": src, "eval": name, "seed": a.seed, "method": a.method,
                                "y_true": y, "y_pred": p.argmax(1)})
            for c, cname in enumerate(B.CLASSES):
                out[f"p_{cname}"] = p[:, c]
            rows.append(out)
            print(" ", name, "bal_acc =", round(float(B.metrics(y, p)["bal_acc"]), 4))
        pd.concat(rows, ignore_index=True).to_csv(a.out, index=False)  # saved after each direction


if __name__ == "__main__":
    main()