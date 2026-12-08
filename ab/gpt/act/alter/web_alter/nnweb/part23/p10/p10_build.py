"""P10 cells (no training), built from the record (record_97.py 37e8bbd4) by exact text replacement. Usage: python3 p10_build.py OUT_DIR
R: the record unchanged (EfficientNet-B3 pooled + EfficientNet-B1 through two random fractal units, Linear(1664, 10)).
A: the record with backbone A EfficientNet-B3 replaced by EfficientNet-V2-S (torchvision weights DEFAULT); nothing else.
S: EfficientNet-V2-S alone: the record with branch B (EfficientNet-B1 + fractal units) removed, so the pooled V2-S
   features go straight into the classifier (Linear(1280, 10)).
supported_hyperparameters, train_setup and learn stay identical (checked by ast)."""
import ast
import hashlib
import sys
from pathlib import Path

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
rec = (Path(__file__).resolve().parent / "record_97.py").read_text()
assert hashlib.md5(rec.encode()).hexdigest()[:8] == "37e8bbd4"


def rep(s, old, new):
    assert s.count(old) == 1, old[:60]
    return s.replace(old, new)


A = rep(rec, 'self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)',
        'self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)  # P10: B3 -> V2-S')
S = rep(A, '''        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch

        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
''', '''        # P10 S: branch B (EfficientNet-B1 + fractal units) removed; V2-S features go straight to the classifier
        self.features = nn.Sequential()
''')
S = rep(S, '''        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_bf = adaptive_pool_flatten(self.features(x_bf))
        fused = torch.cat([f_a, f_bf], dim=1)''', '''        fused = f_a''')


def prot(code):
    t = ast.parse(code)
    return {n.name: ast.dump(n) for n in ast.walk(t) if isinstance(n, ast.FunctionDef)
            and n.name in ("supported_hyperparameters", "train_setup", "learn")}


for name, code in (("R", rec), ("A", A), ("S", S)):
    assert prot(code) == prot(rec), name
    (OUT / f"{name}.py").write_text(code)
    print(name, hashlib.md5(code.encode()).hexdigest()[:8])
