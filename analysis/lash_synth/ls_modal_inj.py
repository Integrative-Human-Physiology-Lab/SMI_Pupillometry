"""lash_synth/ls_modal_inj.py -- the large synthetic injection test (local bump / cos 2theta under lashes) for several weight sets, A10G.
Weights are read from the private volume (/inj/weights/lashnet_<tag>.pt, lashfree_<tag>.pt); results to /inj/validation/.
    PYTHONUTF8=1 modal run ls_modal_inj.py --tags v3,v3da --ninj 1500 --delta -3,2"""
import modal
app = modal.App("lash-synth-inj")
vol = modal.Volume.from_name("lash-synth-data")
image = (modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.6.0", "numpy<2.3", "opencv-python-headless", "matplotlib", "ninja"))

@app.function(image=image, gpu="A10G", cpu=2.0, memory=16384, timeout=3 * 3600, volumes={"/data": vol})
def run(tags: str = "v3,v3da", ninj: int = 1500, delta: str = "-3,2"):
    import os, shutil, subprocess, sys, time
    W = "/tmp/code"; shutil.copytree("/data/code", W, dirs_exist_ok=True); OUT = "/data/inj"; os.makedirs(OUT + "/weights", exist_ok=True)
    if os.path.exists("/data/out_v3da/weights/lashnet_latest.pt"):
        shutil.copy("/data/out_v3da/weights/lashnet_latest.pt", OUT + "/weights/lashnet_v3da.pt"); shutil.copy("/data/out_v3da/weights/lashfree_latest.pt", OUT + "/weights/lashfree_v3da.pt")
    env = dict(os.environ, LS_NO_LOCK="1", LS_OUT=OUT + "/", LS_SR_KERNELS=W + "/sr_kernels.cu", LS_KERNEL_PYD="/nonexistent.pyd",
               LS_EYELASHNET_OURS=W + "/EyelashNet_ours", LS_EYELASHNET_PRE=W + "/EyelashNet_pretrained/best_model.pth", TORCH_EXTENSIONS_DIR="/tmp/torch_ext")
    out = {}
    for tag in tags.split(","):
        t0 = time.time()
        r = subprocess.run([sys.executable, "-u", W + "/ls_eval.py", "--n", "1", "--nfree", "1", "--figs", "0", "--ninj", str(ninj), f"--inj_delta={delta}",
                            "--weights", tag, "--tag", f"_inj_{tag}"], env=env, cwd=W)
        vol.commit(); out[tag] = dict(rc=r.returncode, hours=(time.time() - t0) / 3600); print(tag, out[tag], flush=True)
    return out

@app.local_entrypoint()
def main(tags: str = "v3,v3da", ninj: int = 1500, delta: str = "-3,2"):
    print(run.remote(tags, ninj, delta))
