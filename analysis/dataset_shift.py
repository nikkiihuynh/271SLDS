"""
Addresses RQ2: which differences between HAM10000 and BCN20000 are associated with the cross dataset performance degradation?

Stages (--stages; default stage runs the first three):
    class_dist : class counts per dataset, Jensen-Shannon distance, previous ratios
    image_stats : image size, black border fraction, Lab color statistics (+ effect sizes, KS tests)
    embeddings : ImageNet-ResNet50 embeddings, t-SNE plot, dataset classification classifier (overall & within each class and is grouped by lesion)
    per_class : per class recall in distribution versus cross dataset from the saved predictions
"""
import argparse
import glob
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as py
import pandas as pd
from PIL import Image, ImageFile
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ImageFile.LOAD_TRUNCATED_IMAGES = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))

DS_NAMES = {"ham": "HAM10000", "bcn": "BCN20000"}
BLACK_THR = 15 # crop black border threshold

# ---- data ----
def load_data(a):
    import baseline_cross_dataset as B 
    data = {"ham": B.build_ham(a.ham_csv, a.ham_dirs),
            "bcn": B.build_bcn(a.bcn_gt, a.bcn_meta, a.bcn_dir)}
    for k, d in data.items():
        d["dataset"] = k
        d["group"] = k + "_" + d["group"].astype(str) # avoid id collisions across dataserts
    return B, data

def class_matched_sample(data, n_per_class, seed, n_classes):
    parts = []
    for k, d in data.items():
        for c in range(n_classes):
            sub = d[d["label"] == c]
            parts.append(sub.sample(n=min(n_per_class, len(sub)), random_state=seed))
    return pd.concat(parts, ignore_index=True)

# ---- stage 1 ----
def stage_class_dist(a, B, data, outdir):
    classes = B.CLASSES
    counts = pd.DataFrame({k: py.bincount(d["label"], minlength=len(classes)) for k, d in data.items()}, index=classes)
    props = counts / counts.sum()
    out = counts.add_suffix("_n").join(props.add_suffix("_prop"))
    out["ratio_bcn_over_ham"] = props["bcn"] / props["ham"]
    out.to_csv(os.path.join(outdir, "class_distribution.csv"))
    js = float(jensenshannon(props["ham"], props["bcn"], base=2))
    with open(os.path.join(outdir, "class_distribution_js.txt"), "w") as f:
        f.write(f"Jensen Shannon distance (base 2, 0=identical, 1=disjoint): {js:.4f}\n")
    print("\n== Class Distribution ==")
    print(out.round(3).to_string())
    print(f"Jensen Shannon distance between class priors: {js:.3f}")
    ax = props.rename(columns=DS_NAMES).plot.bar(figsize=(7, 4))
    ax.set_ylabel("Share of Dataset")
    ax.set_title(f"Class Distribution (JS distance = {js:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "class_distribution.png"), dpi=150)
    plt.close()

# ---- stage 2 ----
def rgb2lab(rgb):
    # sRGB uint8 array (H, W, 3) -> L, a, b arrays (D65).
    c = rgb.astype(py.float64) / 255.0
    c = py.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = py.array([[0.4124564, 0.3575761, 0.1804375],
                 [0.2126729, 0.7151522, 0.0721750],
                 [0.0193339, 0.1191920, 0.9503041]])
    xyz = (c @ m.T) / py.array([0.95047, 1.0, 1.08883])
    f = py.where(xyz > 0.008856, py.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])

def image_features(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    gray = py.asarray(img.convert("L"))
    ys, xs = py.where(gray > BLACK_THR)
    box = (0, 0, w, h) if len(ys) == 0 else (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    L, A, Bc = rgb2lab(py.asarray(img.crop(box).resize((128, 128))))
    return {"width": w, "height": h, "aspect": w / h,
            "black_frac": float((gray <= BLACK_THR).mean()),
            "crop_frac": (box[2] - box[0]) * (box[3] - box[1]) / (w * h),
            "L_mean": L.mean(), "a_mean": A.mean(), "b_mean": Bc.mean(),
            "L_std": L.std(), "a_std": A.std(), "b_std": Bc.std()}

def stage_image_stats(a, B, data, sample, outdir):
    cache = os.path.join(outdir, "image_stats.csv")
    stats = pd.read_csv(cache) if os.path.exists(cache) else None
    if stats is not None and list(stats["path"]) == list(sample["path"]):
        print("\nLoaded cached", cache)
    else:
        feats = []
        for i, p in enumerate(sample["path"]):
            feats.append(image_features(p))
            if (i + 1) % 500 == 0:
                print(f"  image stats: {i + 1}/{len(sample)}")
        stats = pd.concat([sample[["path", "label", "dataset", "group"]].reset_index(drop=True),
                           pd.DataFrame(feats)], axis=1)
        stats.to_csv(cache, index=False)
    cols = [c for c in stats.columns if c not in ("path", "label", "dataset", "group")]
    rows = []
    for c in cols:
        x, y = stats.loc[stats.dataset == "ham", c], stats.loc[stats.dataset == "bcn", c]
        pooled = py.sqrt((x.var() + y.var()) / 2)
        rows.append({"feature": c, "ham_mean": x.mean(), "ham_std": x.std(), "ham_median": x.median(),
                     "bcn_mean": y.mean(), "bcn_std": y.std(), "bcn_median": y.median(),
                     "cohens_d": (x.mean() - y.mean()) / pooled if pooled > 0 else py.nan,
                     "ks_stat": ks_2samp(x, y).statistic})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(outdir, "image_stats_summary.csv"), index=False)
    print("\n== Image statistics (class-matched sample) ==")
    print(summ.round(3).to_string(index=False))
    show = ["width", "black_frac", "crop_frac", "L_mean", "a_mean", "b_mean", "L_std", "b_std"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, c in zip(axes.ravel(), show):
        for k in ("ham", "bcn"):
            ax.hist(stats.loc[stats.dataset == k, c], bins=30, alpha=0.55, density=True, label=DS_NAMES[k])
        ax.set_title(c)
    axes[0, 0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "image_stats_hist.png"), dpi=150)
    plt.close()
    return stats

# ---- stage 3 ----
def extract_embeddings(B, sample, a):
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Dataset

    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class DS(Dataset):
        def __len__(self):
            return len(sample)

        def __getitem__(self, i):
            img = B.crop_black_border(Image.open(sample["path"].iloc[i]).convert("RGB"))
            return tf(img)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    net.fc = nn.Identity()
    net = net.to(dev).eval()
    out = []
    with torch.no_grad():
        for i, x in enumerate(DataLoader(DS(), batch_size=a.bs, num_workers=a.workers)):
            out.append(net(x.to(dev)).cpu().numpy())
            if (i + 1) % 10 == 0:
                print(f"  embeddings: batch {i + 1}")
    return py.concatenate(out)


def domain_auc(X, domain, groups, model, n_splits=5, seed=0):
    """Cross-validated AUC of predicting the source dataset, with folds grouped by lesion."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs = []
    for tr, te in cv.split(X, domain, groups):
        if len(set(domain[tr])) < 2 or len(set(domain[te])) < 2:
            continue
        m = clone(model).fit(X[tr], domain[tr])
        aucs.append(roc_auc_score(domain[te], m.predict_proba(X[te])[:, 1]))
    return (float(py.mean(aucs)), float(py.std(aucs)), len(aucs)) if aucs else (py.nan, py.nan, 0)


def stage_embeddings(a, B, data, sample, stats, outdir):
    classes = B.CLASSES
    cache = os.path.join(outdir, "embeddings.npz")
    if os.path.exists(cache) and len(py.load(cache)["emb"]) == len(sample):
        emb = py.load(cache)["emb"]
        print("\nLoaded cached", cache)
    else:
        emb = extract_embeddings(B, sample, a)
        py.savez_compressed(cache, emb=emb)
    domain = (sample["dataset"] == "bcn").astype(int).values  # 1 = BCN20000
    groups, labels = sample["group"].values, sample["label"].values

    # t-SNE plot
    z = PCA(n_components=50, random_state=0).fit_transform(StandardScaler().fit_transform(emb))
    z2 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(z)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for k in ("ham", "bcn"):
        m = (sample["dataset"] == k).values
        axes[0].scatter(z2[m, 0], z2[m, 1], s=5, alpha=0.5, label=DS_NAMES[k])
    axes[0].legend(markerscale=3)
    axes[0].set_title("t-SNE of ResNet50 embeddings: by dataset")
    for c, name in enumerate(classes):
        m = labels == c
        axes[1].scatter(z2[m, 0], z2[m, 1], s=5, alpha=0.5, label=name)
    axes[1].legend(markerscale=3)
    axes[1].set_title("same embedding: by class")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "tsne_embeddings.png"), dpi=150)
    plt.close()

    # domain classifiers: embeddings vs simple image statistics
    emb_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    stat_model = HistGradientBoostingClassifier(random_state=0, min_samples_leaf=5)
    colour_cols = ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std"]
    stat_cols = [c for c in stats.columns if c not in ("path", "label", "dataset", "group")]
    feature_sets = {"embeddings": (emb, emb_model),
                    "stats_all (incl. size/border)": (stats[stat_cols].values, stat_model),
                    "colour_only": (stats[colour_cols].values, stat_model)}
    rows = []
    for fs, (X, model) in feature_sets.items():
        mu, sd, n = domain_auc(X, domain, groups, model)
        rows.append({"features": fs, "scope": "all (class-matched)", "auc_mean": mu, "auc_std": sd,
                     "folds": n, "n": len(X)})
        for c, name in enumerate(classes):
            idx = py.where(labels == c)[0]
            if min((domain[idx] == 0).sum(), (domain[idx] == 1).sum()) < 20:
                continue
            mu, sd, n = domain_auc(X[idx], domain[idx], groups[idx], model)
            rows.append({"features": fs, "scope": name, "auc_mean": mu, "auc_std": sd,
                         "folds": n, "n": len(idx)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(outdir, "domain_classifier_auc.csv"), index=False)
    print("\n== 'Which dataset is this image from?' classifier (AUC 0.5 = indistinguishable) ==")
    print(res.round(3).to_string(index=False))

# ---- stage 4 ----
def stage_per_class(a, B, outdir):
    files = glob.glob(a.predictions)
    if not files:
        print(f"\n[per_class] no files match {a.predictions}; run save_baseline_predictions.py first")
        return
    classes = B.CLASSES
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["kind"] = py.where(df["eval"].str.contains("in-dist"), "in_dist", "cross")
    rows = []
    for (tr, kind, seed), g in df.groupby(["train", "kind", "seed"]):
        for c, name in enumerate(classes):
            sub = g[g["y_true"] == c]
            if len(sub):
                rows.append({"train": tr, "kind": kind, "seed": seed, "class": name,
                             "n": len(sub), "recall": float((sub["y_pred"] == c).mean())})
    r = pd.DataFrame(rows)
    piv = r.groupby(["train", "class", "kind"])["recall"].mean().unstack("kind")
    piv["recall_drop"] = piv["in_dist"] - piv["cross"]
    piv = piv.reindex(classes, level="class")
    piv.to_csv(os.path.join(outdir, "per_class_recall.csv"))
    print("\n== Per-class recall: in-distribution vs cross-dataset (mean over seeds) ==")
    print(piv.round(3).to_string())
    for tr, g in piv.groupby(level="train"):
        g = g.droplevel("train").reindex(classes)
        ax = g[["in_dist", "cross"]].plot.bar(figsize=(7, 4))
        ax.set_ylabel("recall")
        ax.set_title(f"Per-class recall, trained on {DS_NAMES[tr]}")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, f"per_class_recall_{tr}.png"), dpi=150)
        plt.close()
    cross = df[df["kind"] == "cross"]
    for tr, g in cross.groupby("train"):
        cm = pd.crosstab(g["y_true"].map(dict(enumerate(classes))), g["y_pred"].map(dict(enumerate(classes))),
                         normalize="index").reindex(index=classes, columns=classes).fillna(0)
        cm.to_csv(os.path.join(outdir, f"confusion_cross_{tr}.csv"))

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham_csv"); ap.add_argument("--ham_dirs", nargs="+")
    ap.add_argument("--bcn_gt"); ap.add_argument("--bcn_meta"); ap.add_argument("--bcn_dir")
    ap.add_argument("--stages", nargs="+", default=["class_dist", "image_stats", "embeddings"],
                    choices=["class_dist", "image_stats", "embeddings", "per_class"])
    ap.add_argument("--n_per_class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--predictions", default="results/rq2/predictions_*.csv")
    ap.add_argument("--outdir", default="results/rq2")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)

    B, data = load_data(a)
    for k, d in data.items():
        print(f"{DS_NAMES[k]}: {len(d)} images, {d['group'].nunique()} lesions")
    sample = class_matched_sample(data, a.n_per_class, a.seed, len(B.CLASSES))
    print("class-matched sample:", sample.groupby("dataset").size().to_dict())

    if "class_dist" in a.stages:
        stage_class_dist(a, B, data, a.outdir)
    stats = None
    if "image_stats" in a.stages or "embeddings" in a.stages:
        stats = stage_image_stats(a, B, data, sample, a.outdir)
    if "embeddings" in a.stages:
        stage_embeddings(a, B, data, sample, stats, a.outdir)
    if "per_class" in a.stages:
        stage_per_class(a, B, a.outdir)
    print("\nDone. Outputs in", a.outdir)


if __name__ == "__main__":
    main()