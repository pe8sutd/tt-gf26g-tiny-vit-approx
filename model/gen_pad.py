"""Copy model/weights.json and pad/tt_bridge.py into pad/index.html."""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__))
p = os.path.join(here, "..", "pad", "index.html")
q = json.load(open(os.path.join(here, "weights.json")))
q = {k: q[k] for k in ("We", "R", "C", "u", "su", "M", "bv", "SS", "VS", "HK", "HMAX", "G", "b")}
br = open(os.path.join(here, "..", "pad", "tt_bridge.py")).read()
s = open(p).read()
s = re.sub(r"// WEIGHTS-BEGIN\n.*?// WEIGHTS-END", lambda m: "// WEIGHTS-BEGIN\nconst Q = " + json.dumps(q, separators=(",", ":")) + ";\n// WEIGHTS-END", s, flags=re.S)
s = re.sub(r"// BRIDGE-BEGIN\n.*?// BRIDGE-END", lambda m: "// BRIDGE-BEGIN\nconst BRIDGE = " + json.dumps(br) + ";\n// BRIDGE-END", s, flags=re.S)
open(p, "w").write(s)
print("updated", p)
