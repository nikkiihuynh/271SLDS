"""
Experiments use the same data, splits, seeds, training loops, and metrics as the baseline, with only one change per method.
    --method baseline: light augmentation (reproduces the baseline)
    --method aug_photometric: baseline augmentation and strong color / blur augmentation
    --method aug_mix: photometric, random-resized crop, and random erasing
    --method lddg: ResNet50 and variational latent head with rank and KL regularization (LDDG, Li et al. [5])

The baseline script is imported therefore they must be in the same folder (experiments/).
"""
import argparse
import json
import os
import numpy as py
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image, ImageFile
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
ImageFile.LOAD_TRUNCATED_IMAGES = True

import baseline_cross_dataset as B # same loaders, split, predict(), metrics(), seeds

DEVICE = B.DEVICE
NC = len(B.CLASSES)
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
METHODS = ["baseline", "aug_photometric", "aug_mix", "lddg"]

AUG_TEXT = {
    "baseline": "hflip, vflip, rotation(20), black-border crop",
    "aug_photometric": "baseline + ColorJitter(0.4,0.4,0.4,0.1), RandomGrayscale(0.1), "
                       "GaussianBlur(p=0.3), black-border crop",
    "aug_mix": "RandomResizedCrop(0.6-1.0), flips, rotation(20), RandomAffine(translate 0.1, shear 10), "
               "ColorJitter, RandomGrayscale, GaussianBlur, RandomErasing(p=0.5), black-border crop",
    "lddg": "hflip, vflip, rotation(20), black-border crop",
}

# ---- transforms ----
def train_transform(method):
    flips = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20)]
    color = [T.ColorJitter(0.4, 0.4, 0.4, 0.1), T.RandomGrayscale(0.1), T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3)]
    if method in ("baseline", "lddg"): # same as baseline pipeline
        return T.Compose([T.Resize((224, 224))] + flips + [T.ToTensor(), NORM])
    if method == "aug_photometric":
        return T.Compose([T.Resize((224, 224))] + flips + color + [T.ToTensor(), NORM])
    if method == "aug_mix":
        return T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)),
                          T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
                          T.RandomAffine(0, translate=(0.1, 0.1), shear=10)] + color + [T.ToTensor(), NORM, T.RandomErasing(p=0.5, scale=(0.02, 0.15), value=0)])
    raise ValueError(method)

class AugDS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = B.crop_black_border(Image.open(r["path"]).convert("RGB"))
        return self.tf(img), int(r["label"])

# ---- LDDG ----
class LDDGNet(nn.Module):
    # ResNet50 features -> variational latent(mu, logvar) -> linear classifier
    def __init__(self, n_classes, latent=80, hidden=512):
        super().__init__()
        r = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        r.fc = nn.Identity()
        self.backbone = r

        def head():
            return nn.Sequential(nn.Linear(2048, hidden), nn.ReLU(), nn.Linear(hidden, latent))

        self.mu, self.logvar = head(), head()
        self.cls = nn.Linear(latent, n_classes) # linear classifier similar to [5]

    def encode(self, x):
        h = self.backbone(x)
        return self.mu(h), self.logvar(h)

    def forward(self, x): # deterministic path for B.predict() during evaluation
        mu, _ = self.encode(x)
        return self.cls(mu)

    def forward_train(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) # reparameterization
        return self.cls(z), mu, logvar, z

def rank_loss(z, n_classes): # (C + 1) - th singular value: measures how much the latent matrix exceeds the desired rank C
    s = torch.linalg.svdvals(z.float())
    return s[n_classes] if s.numel() > n_classes else z.new_zeros(())

def kl_loss(mu, logvar): # KL(q(z|x) || N(0, I)), averaged over batch & latent dimensions
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

def make_model(a):
    return LDDGNet(NC).to(DEVICE) if a.method == "lddg" else B.make_model(a.backbone)

# ---- training ----
def train(model, tr_df, val_df, a, run=None):
    counts = py.bincount(tr_df["label"], minlength=NC).astype(float)
    w = torch.tensor(counts.sum() / (NC * py.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    ce = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    dl = DataLoader(AugDS(tr_df, train_transform(a.method)), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    best, best_state, bad = -1, None, 0
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            if a.method == "lddg":
                logits, mu, logvar, z = model.forward_train(x)
                loss = (ce(logits, y) + a.lambda_rank * rank_loss(z, NC) + a.lambda_kl * kl_loss(mu, logvar))
            else:
                loss = ce(model(x), y)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        yv, pv = B.predict(model, val_df, a.bs, a.workers)
        score = balanced_accuracy_score(yv, pv.argmax(1)) # for source validation only
        print(f"    epoch {ep + 1}: train loss={tot / n:.4f}    val bal_acc={score:.4f}")
        if run is not None:
            run.log({"epoch": ep + 1, "train_loss": tot / n, "val_bal_acc": score})
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    return model, best

# ---- main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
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
    ap.add_argument("--lambda_rank", type=float, default=0.001)
    ap.add_argument("--lambda_kl", type=float, default=0.4) # tune on source val only
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    ap.add_argument("--wandb_project", default="skin-lesion-dataset-shift")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    data = {"ham": B.build_ham(a.ham_csv, a.ham_dirs), 
            "bcn": B.build_bcn(a.bcn_gt, a.bcn_meta, a.bcn_dir)}
    splits = {k: B.lesion_split(d, seed=0) for k, d in data.items()}
    cfg_path = a.out.replace(".csv", "_config.json")
    B.save_config(a, data, splits, cfg_path)
    with open(cfg_path) as f: # record differences
        cfg = json.load(f)
    cfg["method"] = a.method
    cfg["fixed_settings"]["augmentation"] = AUG_TEXT[a.method]
    if a.method == "lddg":
        cfg["fixed_settings"]["lddg"] = {"latent_dim": 80, "lambda_rank": a.lambda_rank, "lambda_kl": a.lambda_kl, "rank_target": NC}
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    rows = []
    for src, tgt in [("ham", "bcn"), ("bcn", "ham")]:
        tr, val, te = splits[src]
        for seed in a.seeds:
            print(f"\n=== {a.method} | train {src} | seed {seed}")
            B.set_seed(seed)
            run = None
            if a.wandb:
                import wandb
                run = wandb.init(project=a.wandb_project, name=f"{a.method}-{src}-s{seed}", config={**vars(a), "train_on": src, "seed": seed}, reinit=True)
            model, best_val = train(make_model(a), tr, val, a, run)
            for name, df in [(f"{src}_test (in-dist)", te), (f"{tgt}_full (cross)", data[tgt])]:
                y, p = B.predict(model, df, a.bs * 2, a.workers)
                m = B.metrics(y, p)
                rows.append({"method": a.method, "train": src, "eval": name, "seed": seed, "src_val_bal_acc": best_val, **m})
                print(" ", name, {k: round(float(v), 4) for k, v in m.items()})
                if run is not None:
                    run.log({f"{name}/{k}": float(v) for k, v in m.items()})
            if run is not None:
                run.finish()
            pd.DataFrame(rows).to_csv(a.out, index=False) # saved after every run

if __name__ == "__main__":
    main()