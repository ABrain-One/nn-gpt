"""P3: build the five architecture variants of the pretrained record (no LLM, no training).
Usage: python3 p3_build.py RECORD_97.py OUT_DIR
Every variant keeps supported_hyperparameters, train_setup and learn of the record unchanged (checked: ast-identical),
and its backbones EfficientNet-B3 (A) and EfficientNet-B1 (B) with ImageNet weights. Changes (protocol P3):
  V1  random fractal branch removed: B1's pooled 1280-d features go straight into the concatenation
  V2  V1 + classifier initialised from both ImageNet classifiers via the fixed CIFAR-10 class mapping (MAP below)
  V3  V1 + BatchNorm running statistics frozen (BN modules kept in eval mode; their weights stay trainable)
  V4  V1 + stem and first two stages of both backbones frozen (features[0:3], requires_grad False)
  V5  V1 + V2 + V3 + V4
"""
import ast
import hashlib
import sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
REC = SRC.read_text()
assert hashlib.md5(REC.encode()).hexdigest()[:8] == "37e8bbd4", "record md5"
PROTECTED = ("supported_hyperparameters", "train_setup", "learn")


def prot(code):
    out = {}
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name in PROTECTED:
            out.setdefault(node.name, ast.dump(node, include_attributes=False))
    return out


def rep(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:60])
    return t.replace(a, b)


FRACTAL_INIT = """        self.features = nn.Sequential()
        curr_ch = 1280
        channels = [64 * (2 ** i) for i in range(2)]
        for i, out_ch in enumerate(channels):
            self.features.add_module(f"unit{i+1}", FractalUnit(curr_ch, out_ch, 2, 0.15, dropout_prob))
            curr_ch = out_ch
"""
FRACTAL_FWD = """        x_bf = self.backbone_b(x)
        if x_bf.dim() == 2:
            x_bf = x_bf.unsqueeze(-1).unsqueeze(-1)
        if x_bf.shape[-1] < 14:
            x_bf = torch.nn.functional.interpolate(x_bf, size=(14,14), mode='nearest')
            
        f_bf = adaptive_pool_flatten(self.features(x_bf))
"""
INFER = "        self.infer_dimensions_dynamically(in_shape, out_shape[0])\n"

SEMANTIC_HELPERS = '''
# -------------------------------------------------
# P3: classifier initialised from the ImageNet classifiers (fixed CIFAR-10 class mapping)
# -------------------------------------------------
_BIRDS = list(range(7, 25)) + list(range(80, 101)) + list(range(127, 147))
_DOGS = list(range(151, 269))
P3_MAP = [  # CIFAR-10 class order: names of ImageNet-1k classes (torchvision meta["categories"]) or index ranges
    ("airplane", ["airliner", "warplane", "wing"]),
    ("automobile", ["beach wagon", "cab", "convertible", "jeep", "limousine", "minivan", "Model T", "racer",
                    "sports car"]),
    ("bird", _BIRDS),
    ("cat", ["tabby", "tiger cat", "Persian cat", "Siamese cat", "Egyptian cat"]),
    ("deer", []),  # ImageNet-1k has no deer class: this row starts at zero
    ("dog", _DOGS),
    ("frog", ["bullfrog", "tree frog", "tailed frog"]),
    ("horse", ["sorrel"]),
    ("ship", ["aircraft carrier", "catamaran", "container ship", "fireboat", "lifeboat", "liner", "pirate",
              "schooner", "speedboat", "submarine", "trimaran", "yawl"]),
    ("truck", ["fire engine", "garbage truck", "moving van", "pickup", "tow truck", "trailer truck"]),
]


def imagenet_head_10(model_name):
    """(W10, b10): rows = mean of the ImageNet classifier rows of each CIFAR-10 class (zeros if none)."""
    m = torchvision.models.get_model(model_name, weights="DEFAULT")
    lin = m.classifier[-1]
    cats = torchvision.models.get_model_weights(model_name).DEFAULT.meta["categories"]
    W, b = lin.weight.detach().clone(), lin.bias.detach().clone()
    W10, b10 = torch.zeros(10, W.shape[1]), torch.zeros(10)
    for c, (_, items) in enumerate(P3_MAP):
        idx = [cats.index(i) if isinstance(i, str) else i for i in items]
        if idx:
            W10[c], b10[c] = W[idx].mean(0), b[idx].mean()
    del m
    return W10, b10
'''
SEMANTIC_CALL = """        # P3: classifier = [ImageNet head of A, mapped | ImageNet head of B, mapped]
        wa, ba = imagenet_head_10("efficientnet_b3")
        wb, bb = imagenet_head_10("efficientnet_b1")
        with torch.no_grad():
            self.classifier.weight.copy_(torch.cat([wa, wb], dim=1))
            self.classifier.bias.copy_(ba + bb)
"""
BN_TRAIN = '''
    def train(self, mode: bool = True):
        """P3: BatchNorm running statistics stay as pretrained (BN modules in eval mode); their weights still train."""
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self
'''
FREEZE = """        # P3: stem and first two stages of both backbones frozen
        for bb in (self.backbone_a, self.backbone_b):
            for p in bb.m[0][0:3].parameters():
                p.requires_grad = False
"""


def v1(t):
    t = rep(t, FRACTAL_INIT, "")
    t = rep(t, FRACTAL_FWD, "        f_bf = adaptive_pool_flatten(self.backbone_b(x))\n")
    return t


def add_semantic(t):
    t = rep(t, "def supported_hyperparameters():", SEMANTIC_HELPERS.lstrip("\n") + "\n\ndef supported_hyperparameters():")
    return rep(t, INFER, INFER + SEMANTIC_CALL)


def add_bn(t):
    return rep(t, "    def infer_dimensions_dynamically(self, in_shape, num_classes):",
               BN_TRAIN.lstrip("\n") + "\n    def infer_dimensions_dynamically(self, in_shape, num_classes):")


def add_freeze(t):
    return rep(t, INFER, FREEZE + INFER)


V = {"V1": v1(REC)}
V["V2"] = add_semantic(V["V1"])
V["V3"] = add_bn(V["V1"])
V["V4"] = add_freeze(V["V1"])
V["V5"] = add_bn(add_freeze(add_semantic(V["V1"])))
OUT.mkdir(parents=True, exist_ok=True)
for k, code in V.items():
    assert prot(code) == prot(REC), f"{k}: protected functions changed"
    ast.parse(code)
    (OUT / f"{k}.py").write_text(code)
    print(k, hashlib.md5(code.encode()).hexdigest()[:8], len(code.splitlines()), "lines")
