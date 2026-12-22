"""Inputs for the light decomposition (f305: 2 / 4 bounces, goggleDark alone vs + black goggle enclosure) and the one full
render (5 frames, 4 bounces, enclosure) - cornea out of PT light transport, v2 lash population. usage: light_inputs.py dir"""
import sys, json
o = sys.argv[1]; J = json.load(open(o + "/input_c70.json"))
J.update(lashes3dFile=o + "/lashes_pop70v2.json", ptHideCornea=True, reflections=False, ptNolash=True)
names = []
for enc in (False, True):
    for b in (2, 4):
        K = json.loads(json.dumps(J)); K["frames"] = [f for f in J["frames"] if f["frame"] == 305]; K.update(ptSpp=1024, ptBounces=b, goggleEnclosure=enc)
        n = "d_" + ("enc" if enc else "dark") + f"_b{b}"; json.dump(K, open(f"{o}/input_{n}.json", "w")); names.append(n)
K = json.loads(json.dumps(J)); K.update(ptSpp=512, ptBounces=4, goggleEnclosure=True); json.dump(K, open(o + "/input_e_all.json", "w")); names.append("e_all")
open(o + "/chain_names.txt", "w").write(" ".join(names)); print(names)
