"""submit a lash_multiframe job from a JSON input file (outDir set here). usage: submit_lash.py input.json out_dir [timeout_s]"""
import sys, json
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry")
from analysis.eyemodel import server_client as sc
J = json.load(open(sys.argv[1])); J["outDir"] = sys.argv[2]
jid = sc.post("lash_multiframe", J); print("job", jid, flush=True)
print(json.dumps(sc.wait(jid, float(sys.argv[3]) if len(sys.argv) > 3 else 7200, on_progress=lambda f, m: print(f"{f:.2f} {m}", flush=True)))[:600])
