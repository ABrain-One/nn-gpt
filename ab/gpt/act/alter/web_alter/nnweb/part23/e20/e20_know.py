"""E20 arm K1: append the fixed Part I knowledge text to the prompt material (no LLM, no training).

Usage: python3 e20_know.py LIB_JSON KNOW_TXT OUT_JSON
LIB_JSON is the {record nn: text} file e19_gen.py reads with --extra_info (written by e15_library.py: the 4 library
models and, from round 2, the arm's parents). OUT_JSON gets the same key with the text plus a blank line and KNOW_TXT
(partI_knowledge.txt, md5 fixed in E20_protocol.md). This is the only difference between the arms K0 and K1.
"""
import json
import sys
from pathlib import Path

LIB, KNOW, OUT = (Path(a).expanduser() for a in sys.argv[1:4])
if OUT.exists():
    sys.exit(f"{OUT} exists")
lib = json.loads(LIB.read_text())
if len(lib) != 1:
    sys.exit(f"{LIB}: expected one entry, found {len(lib)}")
know = KNOW.read_text().strip()
out = {k: v.rstrip() + "\n\n" + know + "\n" for k, v in lib.items()}
OUT.write_text(json.dumps(out))
print(f"{OUT}: library text {len(next(iter(lib.values())))} chars + knowledge {len(know)} chars")
