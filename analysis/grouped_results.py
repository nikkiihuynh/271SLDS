import argparse
import glob
import os

import numpy as py
import pandas as pd

METRICS = ["acc", "bal_acc", "macro_f1", "macro_auc", "mel_sens@95spec"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary")
    ap.add_argument("--baseline", default="baseline")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    frames = []
    for f in sorted(glob.glob(os.path.join(a.results, "*", "*_results.csv"))):
        method = os.path.basename(os.path.dirname(f))
        if method in ("summary", "rq2"):
            continue
        d = pd.read_csv(f)
        d["method"] = method
        frames.append(d)
    if not frames:
        raise SystemExit(f"No results found under {a.results}/<method>/*_results.csv")
    df = pd.concat(frames, ignore_index=True)
    df["kind"] = py.where(df["eval"].str.contains("in-dist"), "in_dist", "cross")

    g = df.groupby(["train", "kind", "method"])[METRICS]
    summ = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).round(4)
    summ.to_csv(os.path.join(a.out, "summary_mean_std.csv"))

    rows = []
    for x in METRICS:
        w = df.pivot_table(index=["method", "train", "seed"], columns="kind", values=x)
        d = (w["in_dist"] - w["cross"]).groupby(["train", "method"]).agg(["mean", "std"])
        d.columns = [f"{x}_{c}" for c in d.columns]
        rows.append(d)
    deg = pd.concat(rows, axis=1).round(4)
    deg.to_csv(os.path.join(a.out, "degradation.csv"))

    if a.baseline in df["method"].unique():
        out = []
        for x in METRICS:
            cross = df[df.kind == "cross"].pivot_table(index=["train", "seed"], columns="method", values=x)
            for m in [c for c in cross.columns if c != a.baseline]:
                d = cross[m] - cross[a.baseline]
                for tr, v in d.groupby(level="train"):
                    out.append({"metric": x, "train": tr, "method": m, "delta_mean": v.mean(),
                                "delta_std": v.std(), "seeds_positive": int((v > 0).sum()), "n_seeds": len(v)})
        pd.DataFrame(out).round(4).to_csv(os.path.join(a.out, "paired_delta_vs_baseline.csv"), index=False)

    print(f"Seeds per group:\n{df.groupby(['method', 'train'])['seed'].nunique().unstack()}\n")
    print(summ[["bal_acc_mean", "bal_acc_std", "macro_f1_mean", "macro_auc_mean", "mel_sens@95spec_mean"]].to_string())
    print("\nWritten to", a.out)


if __name__ == "__main__":
    main()