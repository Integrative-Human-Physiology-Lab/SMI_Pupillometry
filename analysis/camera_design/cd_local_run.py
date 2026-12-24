"""camera_design/cd_local_run.py -- run a slice of the synthetic job list LOCALLY on CPU (the Modal workspace ran out of credit).
    CUDA_VISIBLE_DEVICES=-1 python cd_local_run.py jobs.json outdir worker nworkers"""
import sys, os, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cd_tasks as TK
J = json.load(open(sys.argv[1])); out = sys.argv[2]; w, nw = int(sys.argv[3]), int(sys.argv[4]); os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("NTHREADS", "7")))
for j in J[w::nw]:
    if os.path.exists(os.path.join(out, j["id"] + ".json")): continue
    t0 = time.time(); kw = dict(j.get("kw", {}))
    fn = TK.task1_lashes if j["task"] == "t1" else TK.task2_shape
    res, pngs = fn(j["cfg"], dev=torch.device("cpu"), **kw)
    json.dump(dict(res=res, sec=time.time() - t0, gpu="local-cpu"), open(os.path.join(out, j["id"] + ".json"), "w"), indent=1, default=float)
    for k, v in pngs.items(): open(os.path.join(out, f"{j['id']}__{k}.png"), "wb").write(v)
    print(j["id"], f"{time.time() - t0:.0f} s", flush=True)
