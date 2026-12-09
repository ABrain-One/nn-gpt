"""E21: render one configuration into a model file from the NN Dataset pretrained record (no LLM, no training).

The record rl-bb-init-9afa16ef (record_97.py, md5 37e8bbd4) is the template. Only these parts change, everything else
(the TorchVision wrapper, the connector: backbone A globally pooled, backbone B through the record's two FractalUnits,
concatenation and one Linear layer; the forward pass, AMP and the learn loop) stays character for character:
  - the two torchvision backbone names (backbone_a, backbone_b);
  - curr_ch, the channel count of backbone B's output (measured by e21_bench.py, from the catalog);
  - the optimizer in train_setup: SGD(lr, momentum) as in the record, or AdamW(lr, betas=(momentum, 0.999),
    weight_decay=WD); WD is written into the code (not a LEMUR hyperparameter).
A config is {"backbone_a": str, "backbone_b": str, "optimizer": "sgd"|"adamw", "lr": float, "weight_decay": float}.
Usage as a module (render(cfg, channels_b) -> source) or: python3 e21_render.py RECORD.py CFG.json CHANNELS_B OUT.py
"""
import hashlib
import json
import sys
from pathlib import Path

RECORD_MD5 = "37e8bbd4"
A_OLD = 'self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)'
B_OLD = 'self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)'
C_OLD = "curr_ch = 1280"
O_OLD = """        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )"""
O_ADAMW = """        self.optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=prm['lr'],
            betas=(prm['momentum'], 0.999),
            weight_decay=@WD@
        )"""


def template(record_path):
    src = Path(record_path).read_text()
    h = hashlib.md5(src.encode()).hexdigest()[:8]
    if h != RECORD_MD5:
        raise SystemExit(f"record md5 {h} != {RECORD_MD5}")
    for s in (A_OLD, B_OLD, C_OLD, O_OLD):
        if src.count(s) != 1:
            raise SystemExit(f"template part not found exactly once: {s[:60]}")
    return src


def render(src, cfg, channels_b):
    a, b = cfg["backbone_a"], cfg["backbone_b"]
    out = src.replace(A_OLD, f'self.backbone_a = TorchVision("{a}", in_channels=3).to(device)')
    out = out.replace(B_OLD, f'self.backbone_b = TorchVision("{b}", in_channels=3).to(device)')
    out = out.replace(C_OLD, f"curr_ch = {int(channels_b)}")
    if cfg["optimizer"] == "adamw":
        out = out.replace(O_OLD, O_ADAMW.replace("@WD@", repr(float(cfg["weight_decay"]))))
    elif cfg["optimizer"] != "sgd":
        raise ValueError(f"optimizer {cfg['optimizer']}")
    return out


if __name__ == "__main__":
    rec, cfg_f, ch, out_f = sys.argv[1:5]
    Path(out_f).write_text(render(template(rec), json.loads(Path(cfg_f).read_text()), int(ch)))
    print(f"{out_f} written")
