"""camera_design/cd_modal.py -- run the DATA-FREE camera-design simulations on Modal (CPU containers; GPU refused: no payment method).

UPLOADED (and nothing else): this file + cd_model.py + cd_measure.py + cd_tasks.py (code only). Job arguments are synthetic
configuration dicts (sensor/lens/LED parameters, densities, seeds). No video, frame, crop, subject measurement or pose is read
or sent. Results come back as JSON + synthetic PNG renders, saved locally.

    modal run cd_modal.py --jobs jobs.json --out D:/Komisaruk_Lab/Iris\ Study/CAMERA_DESIGN/cloud
"""
import os, json, time, modal

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = ["cd_model.py", "cd_measure.py", "cd_tasks.py"]
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("ffmpeg")
         .pip_install("torch==2.6.0", "numpy<2.3", "scipy", "opencv-python-headless", extra_index_url="https://download.pytorch.org/whl/cpu")
         .add_local_file(os.path.join(HERE, CODE[0]), "/root/cd/" + CODE[0])
         .add_local_file(os.path.join(HERE, CODE[1]), "/root/cd/" + CODE[1])
         .add_local_file(os.path.join(HERE, CODE[2]), "/root/cd/" + CODE[2]))
app = modal.App("iris-camera-design", image=image)

NCPU = 8
# GPU (gpu="L4") was refused by Modal: the workspace has no payment method. CPU containers run on the workspace credits.
@app.function(cpu=float(NCPU), memory=12288, timeout=3600, max_containers=12, retries=0)
def run_job(job):
    import sys, torch, traceback
    torch.set_num_threads(NCPU); sys.path.insert(0, "/root/cd"); import cd_tasks as TK
    t0 = time.time()
    try:
        kw = dict(job.get("kw", {}))
        if job["task"] == "t1": res, pngs = TK.task1_lashes(job["cfg"], dev=torch.device("cpu"), **kw)
        elif job["task"] == "t2": res, pngs = TK.task2_shape(job["cfg"], dev=torch.device("cpu"), **kw)
        else: raise ValueError(job["task"])
        err = None
    except Exception:
        res, pngs, err = None, {}, traceback.format_exc()
    import numpy as np
    def conv(o):
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        return float(o)
    res = json.loads(json.dumps(res, default=conv)) if res is not None else None    # plain JSON types (no numpy needed locally)
    return dict(id=job["id"], res=res, pngs=pngs, err=err, sec=time.time() - t0, gpu="cpu%d" % NCPU)

@app.local_entrypoint()
def main(jobs: str, out: str, limit_usd: float = 6.0):
    J = json.load(open(jobs)); os.makedirs(out, exist_ok=True)
    done = {f[:-5] for f in os.listdir(out) if f.endswith(".json")}
    J = [j for j in J if j["id"] not in done]
    print(f"{len(J)} jobs; uploading only: {[os.path.basename(__file__)] + CODE}")
    rate = NCPU * 0.0000131 + 12 * 0.00000222                 # 8 physical cores + 12 GiB, $/s (modal.com/pricing, 2026-12-24)
    spent = 0.0; t0 = time.time()
    for r in run_job.map(J, order_outputs=False):
        spent += (r["sec"] + 20) * rate                            # + ~20 s container start per job (upper-bound style)
        if r["err"]: print("ERR", r["id"], r["err"][-600:])
        else:
            json.dump(dict(res=r["res"], sec=r["sec"], gpu=r["gpu"]), open(os.path.join(out, r["id"] + ".json"), "w"), indent=1, default=float)
            for k, v in r["pngs"].items(): open(os.path.join(out, f"{r['id']}__{k}.png"), "wb").write(v)
        print(f"{r['id']}: {r['sec']:.0f} s, est. spent ${spent:.2f} (wall {time.time() - t0:.0f} s)", flush=True)
        if spent > limit_usd: print("STOP: estimated spend over the per-run limit"); break
    json.dump(dict(est_usd=spent, wall=time.time() - t0, n=len(J)), open(os.path.join(out, f"_spend_{int(time.time())}.json"), "w"))
