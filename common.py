"""Shared settings, face preprocessing and the Siamese ResNet-50 model."""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMG_SIZE = 224
MARGIN = 1.0
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-3            # new embedding layer
BACKBONE_LR = 1e-5   # fine-tuning the last ResNet block
BLUR_LIMIT = 15.0    # lower Laplacian variance = too blurred

_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def preprocess(bgr, require_face=False, check_blur=False):
    """Detect -> crop -> resize to 224x224 (RGB). Returns None if rejected."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = _detector.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces):
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        bgr = bgr[y:y + h, x:x + w]
    elif require_face:
        return None
    if check_blur and cv2.Laplacian(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < BLUR_LIMIT:
        return None
    return cv2.cvtColor(cv2.resize(bgr, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)


def to_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0  # 0..1


class SiameseNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, 128)
        self.backbone = net
        for name, p in net.named_parameters():
            p.requires_grad = name.startswith(("layer4", "fc"))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():          # keep pretrained BatchNorm statistics fixed
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        return F.normalize(self.backbone((x - self.mean) / self.std), dim=1)


def contrastive_loss(d, y, m=MARGIN):
    """Y=0 same person, Y=1 different person (formula from the synopsis)."""
    return (0.5 * (1 - y) * d.pow(2) + 0.5 * y * torch.clamp(m - d, min=0).pow(2)).mean()
