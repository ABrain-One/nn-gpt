"""P11 cells (no training), built by exact text replacements and checked by ast (protocol P11_protocol.md).
Usage: python3 p11_build.py OUT_DIR [BASE_P5F_CAND1.py]
Sources: record_97.py (37e8bbd4), P4 cell B = record + one-epoch E24 recipe (0f9a1f4b), P4 cell D = V1 + recipe
(af697a23), optional the P5 forced cand_1 (79cb69be, on the machine in ~/p6).
  R    the record.
  Rrec the record + one-epoch recipe = P4 B unchanged.
  B3   EfficientNet-B3 alone: the record with branch B (EfficientNet-B1 + fractal units) removed.
  S    EfficientNet-V2-S alone: B3 with "efficientnet_b3" -> "efficientnet_v2_s" (= P10 S, 47c7fda4).
  Srec V2-S alone + one-epoch recipe: P4 D with B3 -> V2-S, B1 removed; backbone group = backbone_a only, 5x group = classifier.
  CX   ConvNeXt-Tiny alone: S with backbone A built as torchvision convnext_tiny whose classifier keeps LayerNorm2d +
       Flatten and drops only the ImageNet Linear (768 features).
  N    the LLM's new architecture (P5 forced cand_1) on V2-S: "efficientnet_b3" -> "efficientnet_v2_s"; built only if
       the file is given and the replacement occurs exactly once (else left out, see protocol)."""
import ast
import hashlib
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
rec = (H / "record_97.py").read_text(); assert md5(rec) == "37e8bbd4"
B = (H / "p4_B_record_recipe.py").read_text(); assert md5(B) == "0f9a1f4b"
D = (H / "p4_D_V1_recipe.py").read_text(); assert md5(D) == "af697a23"


def rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:60])
    return s.replace(old, new)


def prot(code):
    return {n.name: ast.dump(n) for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)
            and n.name in ("supported_hyperparameters", "train_setup", "learn")}


BRANCH = '''        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch

        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)
'''
FWD = '''        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_bf = adaptive_pool_flatten(self.features(x_bf))
        fused = torch.cat([f_a, f_bf], dim=1)'''
B3 = rep(rep(rec, BRANCH, "        # P11 B3: branch B (EfficientNet-B1 + fractal units) removed\n        self.features = nn.Sequential()\n"), FWD, "        fused = f_a")
LINE_B3 = 'self.backbone_a = TorchVision("efficientnet_b3", in_channels=3).to(device)'
A10 = rep(rec, LINE_B3, 'self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)  # P10: B3 -> V2-S')
S = rep(rep(A10, BRANCH, "        # P10 S: branch B (EfficientNet-B1 + fractal units) removed; V2-S features go straight to the classifier\n        self.features = nn.Sequential()\n"), FWD, "        fused = f_a")  # exactly as p10_build.py
CX = rep(S, 'self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)  # P10: B3 -> V2-S',
         'self.backbone_a = TorchVision("convnext_tiny", in_channels=3, unwrap=False).to(device)  # P11 CX\n'
         '        self.backbone_a.m.classifier[2] = nn.Identity()  # keep ConvNeXt LayerNorm2d + Flatten, drop only the ImageNet Linear')
Srec = rep(D, LINE_B3, 'self.backbone_a = TorchVision("efficientnet_v2_s", in_channels=3).to(device)  # P11 Srec: B3 -> V2-S')
Srec = rep(Srec, '        self.backbone_b = TorchVision("efficientnet_b1", in_channels=3).to(device)\n', '        # P11 Srec: backbone B (EfficientNet-B1) removed\n')
Srec = rep(Srec, '''        f_bf = adaptive_pool_flatten(self.backbone_b(x))
        fused = torch.cat([f_a, f_bf], dim=1)''', '        fused = f_a')
Srec = rep(Srec, "backbone_params = list(self.backbone_a.parameters()) + list(self.backbone_b.parameters())",
           "backbone_params = list(self.backbone_a.parameters())  # P11 Srec: one backbone")
cells = {"R": rec, "Rrec": B, "B3": B3, "S": S, "Srec": Srec, "CX": CX}
for k in ("R", "B3", "S", "CX"):
    assert prot(cells[k]) == prot(rec), k
assert prot(B) != prot(rec)
pd, ps = prot(D), prot(Srec)
assert pd["learn"] == ps["learn"] and pd["supported_hyperparameters"] == ps["supported_hyperparameters"]
assert pd["train_setup"] != ps["train_setup"]
assert md5(S) == "47c7fda4", md5(S)
if len(sys.argv) > 2:  # N is optional: any problem leaves it out (logged), never stops the build of the other cells
    try:
        base = Path(sys.argv[2]).read_text()
        assert md5(base) == "79cb69be", f"base md5 {md5(base)}"
        n_b3 = base.count('"efficientnet_b3"')
        assert n_b3 == 1, f"'efficientnet_b3' occurs {n_b3} times"
        N = base.replace('"efficientnet_b3"', '"efficientnet_v2_s"')
        assert prot(N) == prot(rec), "training functions differ from the record's"
        cells["N"] = N
    except Exception as e:  # noqa: BLE001
        print(f"N not built: {type(e).__name__}: {e}")
for k, c in cells.items():
    (OUT / f"{k}.py").write_text(c)
    print(k, md5(c))
