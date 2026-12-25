"""Ladder rung: the biologically possible strands WITHOUT any deformation (rigid lid pose only; no smooth fields, no contact bend), refitted. usage: ALL=1 PHYS=1 cs_nodef.py FROM TAG ITS"""
import cs_bio as B; from cs_bio import *
M = load_model(FROM); [q.requires_grad_(True) for o in (M.bg, M.up, M.lo) for q in o.parameters()]; [q.requires_grad_(True) for q in (M.p, M.b)]; M.K = 0; M.z.data[:] = 0; M.z0 = M.z.detach().clone()
for S in (M.up, M.lo): S.m.data[:] = 0
train(M, int(sys.argv[3]), lr=1.0, tag="nodef"); r = evaluate(M, TAG, ("std",)); json.dump(r, open(OUT95 + f"nodef_{TAG}.json", "w"), indent=1)
