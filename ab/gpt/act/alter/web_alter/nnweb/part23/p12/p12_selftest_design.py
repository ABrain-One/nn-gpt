import math

import torch
import torch.nn as nn
import torchvision


def supported_hyperparameters():
    return {"lr", "momentum", "dropout"}


class Net(nn.Module):
    """Self-test model for p1_gen.py only (not a P1 candidate): EfficientNet-B0 features, new head, AdamW with a
    cosine schedule over the one epoch."""

    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        m = torchvision.models.get_model("efficientnet_b0", weights="DEFAULT")
        self.backbone_features = m.features
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(float(prm["dropout"])),
                                  nn.Linear(1280, out_shape[0]))
        self.to(device)

    def forward(self, x):
        return self.head(self.backbone_features(x.to(self.device)))

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = torch.optim.AdamW(self.parameters(), lr=prm["lr"], betas=(prm["momentum"], 0.999))

    def learn(self, train_data):
        self.train()
        total = max(1, len(train_data))
        base = [g["lr"] for g in self.optimizer.param_groups]
        for i, (x, y) in enumerate(train_data):
            for g, b in zip(self.optimizer.param_groups, base):
                g["lr"] = b * 0.5 * (1 + math.cos(math.pi * i / total))
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = self.criterion(self(x), y)
            loss.backward()
            self.optimizer.step()
