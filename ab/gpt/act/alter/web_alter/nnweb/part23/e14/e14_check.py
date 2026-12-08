"""E14 phase 0b (read-only, CPU): check the pretrained heuristic and the hyperparameters of the E13 networks.

Usage (on .57, venv active, from ~/nn-gpt): nice -n 19 python ~/e13/e14_check.py
1. Networks flagged 'pretrained' with an epoch-1 accuracy between 74.66 and 95: prints the matched code fragment,
   so we can see whether a from-scratch model was wrongly flagged (then the real from-scratch bar is higher).
2. For the 27 E13 networks: lr, batch, momentum, transform of the dataset's best epoch-1 record.
"""
import re

import ab.nn.api as api

PRE = re.compile(r"pretrained\s*=\s*True|weights\s*=\s*(?!None\b)[A-Za-z_\"']|get_model\(|load_state_dict_from_url|"
                 r"from_pretrained\(|IMAGENET1K|hub\.load\(")
NETS = ("AirNet AlexNet BagNet BayesianNet-1 ComplexNet ConvNeXt DPN107 DPN131 DPN68 DenseNet EfficientNet FractalNet "
        "GoogLeNet ICNet InceptionV3-1 MNASNet MaxVit MobileNetV2 MobileNetV3 RegNet ResNet ShuffleNet SqueezeNet "
        "SwinTransformer UNet2D VGG VisionTransformer").split()

df = api.data(only_best_accuracy=True, task="img-classification", dataset="cifar-10", metric="acc")
df["acc"] = df.accuracy * 100
e1 = df[df.epoch == 1].sort_values("acc", ascending=False).drop_duplicates("nn")
mid = e1[(e1.acc > 74.66) & (e1.acc < 95)]
print(f"epoch-1 networks between 74.66 and 95: {len(mid)}")
groups = {}
for r in mid.itertuples():
    m = PRE.search(str(r.nn_code))
    frag = m.group(0) if m else "(not flagged)"
    pref = re.split(r"-[0-9a-f]{8,}", r.nn)[0]
    groups.setdefault((pref, frag), []).append(r.acc)
for (pref, frag), a in sorted(groups.items(), key=lambda kv: -max(kv[1]))[:30]:
    print(f"  {len(a):5d} nets  max {max(a):6.2f}  prefix {pref:28s} match: {frag}")
print()
print("E13 networks, dataset's best epoch-1 record:")
for n in NETS:
    s = e1[e1.nn == n]
    if s.empty:
        print(f"  {n:18s} -")
        continue
    r = s.iloc[0]
    p = r.prm if isinstance(r.prm, dict) else eval(str(r.prm), {}, {})
    g = lambda k: (f"{p[k]:.4g}" if isinstance(p.get(k), (int, float)) else p.get(k))  # noqa: E731
    print(f"  {n:18s} {r.acc:6.2f}  lr {g('lr')}  batch {p.get('batch')}  mom {g('momentum')}  tf {p.get('transform')}")
