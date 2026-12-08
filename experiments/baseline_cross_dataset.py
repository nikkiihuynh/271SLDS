"""
Baseline: a pretrained ResNet50 that will be trained on one dataset, but tested on both.
Run: HAM10000 -> HAM10000 test, HAM10000 -> BCN20000,
     BCN20000 -> BCN20000 test, BCN20000 -> HAM10000.
"""
import argparse
import json
import platform
import os
import random
import sys
from datetime import datetime
import numpy as py
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as T
import PIL
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

# shared label space of 7 classes
# treat BCN "AK" as HAM "akiec"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MEL = C2I["mel"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---- metadata ----
def build_ham(csv_path, img_dirs):
    df = pd.read_csv(csv_path)
    paths = {}
    for d in img_dirs:
        for f in os.listdir(d):
            paths[os.path.splitext(f)[0]] = os.path.join(d, f)
    df["path"] = df["image_id"].map(paths)
    df["label"] = df["dx"].str.lower().map(C2I)
    df["group"] = df["lesion_id"]
    return df.dropna(subset=["path", "label"])[["path", "label", "group"]].reset_index(drop=True)

def build_bcn(gt_csv, meta_csv, img_dir):
    gt = pd.read_csv(gt_csv)
    meta = pd.read_csv(meta_csv, encoding="utf-8", encoding_errors="replace")
    df = gt.merge(meta, left_on="image", right_on="isic_id", how="inner")
    print(f"BCN: gt rows={len(gt)}, metadata rows={len(meta)}, matched={len(df)}")
    if len(df) < 1000:
        raise RuntimeError("Very few BCN rows matched between gt and metadata --> check IDs.")
    if "image_type" in df.columns:
        df = df[df["image_type"] == "dermoscopic"]
    df =df[(df["SCC"] == 0) & (df["UNK"] == 0)] # remove SCC and UNK
    cols = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
    df = df[df[cols].sum(axis=1) == 1].copy()
    df["label"] = df[cols].values.argmax(1)
    paths = {}
    for root, _, files in os.walk(img_dir):
        for f in files:
            paths[os.path.splitext(f)[0]] = os.path.join(root, f)
    df["path"] = df["image"].map(paths)
    missing = df["path"].isna().sum()
    if missing:
        print(f"BCN: {missing} rows have no image file in {img_dir} -- will be dropped")
    df["group"] = df["lesion_id"].fillna(df["image"])
    return df.dropna(subset=["path"])[["path", "label", "group"]].reset_index(drop=True)

def lesion_split(df, seed=0): # 70-10-20 split where all images of a specific lesion stay in the same split
    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    trval_idx, test_idx = next(outer.split(df, groups=df["group"]))
    trval = df.iloc[trval_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed) # 0.125 * 0.8 = 0.1
    tr_idx, val_idx = next(inner.split(trval, groups=trval["group"]))
    return trval.iloc[tr_idx], trval.iloc[val_idx], df.iloc[test_idx]



# ---- dataset ----
def crop_black_border(img, thr=15): # crop the dark dermatoscope frame (mainly found in BCN20000)
    a = py.asarray(img.convert("L"))
    ys, xs = py.where(a > thr)
    if len(ys) == 0:
        return img
    return img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))

class DermDS(Dataset):
    def __init__(self, df, train):
        self.df = df.reset_index(drop=True)
        norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if train: # baseline - light augmentation
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(20),
                T.ToTensor(),
                norm
            ])
        else:
            self.tf = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                norm
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = crop_black_border(Image.open(row["path"]).convert("RGB"))
        return self.tf(img), int(row["label"])



# ---- model ----
def make_model(name):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
    else:
        raise ValueError(name)
    return m.to(DEVICE)


# ---- metrics ----
@torch.no_grad()
def predict(model, df, bs=64, workers=4):
    model.eval()
    dl = DataLoader(DermDS(df, False), batch_size=bs, num_workers=workers)
    probs, ys = [], []
    for x, y in dl:
        probs.append(torch.softmax(model(x.to(DEVICE)), 1).cpu().numpy())
        ys.append(y.numpy())
    return py.concatenate(ys), py.concatenate(probs)

def metrics(y, p):
    pred = p.argmax(1)
    aucs = []
    for c in range(len(CLASSES)):
        yb = (y == c)
        if 0 < yb.sum() < len(yb):
            aucs.append(roc_auc_score(yb, p[:, c]))
    out = {"acc": (pred == y).mean(),
           "bal_acc": balanced_accuracy_score(y, pred),
           "macro_f1": f1_score(y, pred, average="macro"),
           "macro_auc": float(py.mean(aucs))}
    yb = (y == MEL)
    fpr, tpr, _ = roc_curve(yb, p[:, MEL])
    out["mel_sens@95spec"] = float(tpr[fpr <= 0.05].max())
    return out

# ---- training ----
def train(model, tr_df, val_df, epochs, lr, patience, bs, workers):
    counts = py.bincount(tr_df["label"], minlength=len(CLASSES)).astype(float)
    w = torch.tensor(counts.sum() / (len(CLASSES) * py.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w) # training only - class-weighted loss
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    dl = DataLoader(DermDS(tr_df, True), batch_size=bs, shuffle=True, num_workers=workers, drop_last=True)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(DEVICE)), y.to(DEVICE))
            loss.backward()
            opt.step()
        yv, pv = predict(model, val_df, bs, workers)
        score = balanced_accuracy_score(yv, pv.argmax(1)) # source validation
        print(f"   epoch {ep + 1}: val bal_acc = {score:.4f}")
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model

def set_seed(s):
    random.seed(s)
    py.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)

def save_config(args, data, splits, path): # save details on hardwarem software dependencies, and hyperparameters
    try:
        import psutil
        ram_gb = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        ram_gb = None
    cfg = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "arguments": vars(args),
        "fixed_settings": {
            "input_size": 224, "optimizer": "Adam", "loss": "class-weighted cross-entropy",
            "augmentation": "hflip, vflip, roatation(20), black-border crop",
            "split": "70/10/20 lesion-level (GroupShuffleSplit), split seed 0", "classes": CLASSES,
        },
        "dataset_sizes": {
            k: {"images": len(d), "lesions": int(d["group"].nunique()), "train": len(splits[k][0]), "val": len(splits[k][1]), "test": len(splits[k][2])}
            for k, d in data.items()
        },
        "hardware": {
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count(),
            "cuda_version": torch.version.cuda,
            "cpu": platform.processor() or platform.machine(),
            "cpu_cores": os.cpu_count(),
            "ram_gb": ram_gb,
            "os": platform.platform(),
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__, "torchvision": torchvision.__version__,
            "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": py.__version__, "pillow": PIL.__version__,
        },
    }
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    print("Saved config to ", path)

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ham_csv")
    ap.add_argument("--ham_dirs", nargs="+")
    ap.add_argument("--bcn_gt")
    ap.add_argument("--bcn_meta")
    ap.add_argument("--bcn_dir")
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="baseline_results.csv")
    a = ap.parse_args()

    data = {"ham": build_ham(a.ham_csv, a.ham_dirs), 
            "bcn": build_bcn(a.bcn_gt, a.bcn_meta, a.bcn_dir)}

    for k, d in data.items():
        print(k, len(d), "images,", d["group"].nunique(), "lesions;", 
              dict(zip(CLASSES, py.bincount(d["label"], minlength=len(CLASSES)))))

    splits = {k: lesion_split(d, seed=0) for k, d in data.items()} # use fixed split across the seeds
    save_config(a, data, splits, a.out.replace(".csv", "_config.json"))
    rows = []
    for src, tgt in [("ham", "bcn"), ("bcn", "ham")]:
        tr, val, te = splits[src]
        for seed in a.seeds:
            print(f"\n=== train {src} | seed {seed}")
            set_seed(seed)
            model = train(make_model(a.backbone), tr, val, a.epochs, a.lr, a.patience, a.bs, a.workers)
            for name, df in [(f"{src}_test (in-dist)", te), (f"{tgt}_full (cross)", data[tgt])]:
                y, p = predict(model, df, a.bs * 2, a.workers)
                rows.append({"train": src, "eval": name, "seed": seed, **metrics(y, p)})
                print(" ", name, {k: round(v, 4) for k, v in rows[-1].items() 
                                  if k not in ("train", "eval", "seed")})

    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)
    summ = res.groupby(["train", "eval"]).agg(["mean", "std"]).round(4)
    print("\n", summ.drop(columns="seed"))
    summ.to_csv(a.out.replace(".csv", "_summary.csv"))

if __name__ == "__main__":
    main()