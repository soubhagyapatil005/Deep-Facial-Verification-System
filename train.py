"""Train the Siamese network with contrastive loss and Adam."""
import argparse, json, random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import *


class Pairs(Dataset):
    def __init__(self, items, augment=False):
        self.items = items
        self.aug = T.Compose([T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.2),
                              T.RandomRotation(10)]) if augment else None

    def __len__(self):
        return len(self.items)

    def load(self, path):
        x = to_tensor(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB))
        return self.aug(x) if self.aug else x

    def __getitem__(self, i):
        a, b, y = self.items[i]
        return self.load(a), self.load(b), torch.tensor(float(y))


def run(model, loader, device, opt=None):
    model.train(opt is not None)
    losses, dists, labels = [], [], []
    with torch.set_grad_enabled(opt is not None):
        for a, b, y in loader:
            a, b, y = a.to(device), b.to(device), y.to(device)
            ea, eb = model(torch.cat([a, b])).chunk(2)
            d = torch.norm(ea - eb + 1e-8, dim=1)
            loss = contrastive_loss(d, y)
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            losses.append(loss.item() * len(y))
            dists += d.detach().cpu().tolist()
            labels += y.cpu().tolist()
    return sum(losses) / len(labels), np.array(dists), np.array(labels)


def best_threshold(d, y):
    """Distance <= threshold means 'same person'."""
    cands = np.linspace(0, 2, 401)
    accs = [np.mean((d > t) == y) for t in cands]
    i = int(np.argmax(accs))
    return float(cands[i]), float(accs[i])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)

    pairs = json.loads(Path("data/pairs.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    train_dl = DataLoader(Pairs(pairs["train"], True), BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(Pairs(pairs["val"]), BATCH_SIZE)

    model = SiameseNet(pretrained=not args.no_pretrained).to(device)
    opt = torch.optim.Adam([
        {"params": model.backbone.layer4.parameters(), "lr": BACKBONE_LR},
        {"params": model.backbone.fc.parameters(), "lr": LR}])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)

    Path("outputs").mkdir(exist_ok=True)
    hist = {k: [] for k in ("train_loss", "val_loss", "train_acc", "val_acc")}
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tl, td, ty = run(model, train_dl, device, opt)
        vl, vd, vy = run(model, val_dl, device)
        sched.step(vl)
        t, va = best_threshold(vd, vy)
        ta = float(np.mean((td > t) == ty))
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        print(f"Epoch {epoch}/{args.epochs} loss {tl:.4f}/{vl:.4f} acc {ta:.3f}/{va:.3f}")
        if vl < best:
            best = vl
            torch.save({"model": model.state_dict(), "threshold": t}, "outputs/model.pt")

    for kind in ("loss", "acc"):
        plt.figure()
        plt.plot(hist[f"train_{kind}"], label="train")
        plt.plot(hist[f"val_{kind}"], label="validation")
        plt.xlabel("epoch"); plt.ylabel(kind); plt.legend()
        plt.savefig(f"outputs/{kind}_curve.png", dpi=150)
        plt.close()
