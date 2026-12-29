"""Measure Accuracy, Precision, Recall, Specificity, F1 and the confusion matrix on the test set."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from common import BATCH_SIZE, SiameseNet
from train import Pairs, run

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = torch.load("outputs/model.pt", map_location=device)
model = SiameseNet(pretrained=False).to(device)
model.load_state_dict(ckpt["model"])

pairs = json.loads(Path("data/pairs.json").read_text())
_, d, y = run(model, DataLoader(Pairs(pairs["test"]), BATCH_SIZE), device)
pred = (d > ckpt["threshold"]).astype(int)
cm = confusion_matrix(y.astype(int), pred, labels=[0, 1])
total = cm.sum()
acc = np.trace(cm) / total

rows, support = [], cm.sum(axis=1)
for i, name in enumerate(["Same person", "Different person"]):
    tp = cm[i, i]
    fp, fn = cm[:, i].sum() - tp, cm[i].sum() - tp
    tn = total - tp - fp - fn
    div = lambda a, b: a / b if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    rows.append((name, prec, rec, div(tn, tn + fp), div(2 * prec * rec, prec + rec)))
rows.append(("Weighted avg", *np.average([r[1:] for r in rows], axis=0, weights=support)))

lines = [f"Threshold (distance): {ckpt['threshold']:.3f}", f"Test accuracy: {acc:.4f}", "",
         f"{'Class':<18}{'Precision':>10}{'Recall':>10}{'Specif.':>10}{'F1':>10}"]
lines += [f"{r[0]:<18}" + "".join(f"{v:>10.4f}" for v in r[1:]) for r in rows]
lines += ["", "Confusion matrix (rows=actual, cols=predicted; same, different):", str(cm)]
report = "\n".join(lines)
print(report)
Path("outputs/metrics.txt").write_text(report)

ConfusionMatrixDisplay(cm, display_labels=["Same", "Different"]).plot(cmap="Blues")
plt.savefig("outputs/confusion_matrix.png", dpi=150)
