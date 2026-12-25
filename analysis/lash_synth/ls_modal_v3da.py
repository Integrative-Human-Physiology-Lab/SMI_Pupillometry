"""lash_synth/ls_modal_v3da.py -- Modal run of LashNet / LashFree v3 + real-NIR domain adaptation (A10G).
Inputs on the private volume lash-synth-data (no study data): /code (code, public EyelashNet weights, synthetic phase-2 init),
/pilot (approved pilot DVD crops), /ext (EyelashNet captured mattes, non-commercial research; PopEYE floor bank, CC BY 4.0).
Outputs: /out_v3da (weights, train log, synthetic validation incl. the ~400-pair injection test).
    PYTHONUTF8=1 modal run --detach ls_modal_v3da.py --hours 2.5 --steps 8000"""
import modal
app = modal.App("lash-synth-v3da")
vol = modal.Volume.from_name("lash-synth-data")
image = (modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("libgl1", "libglib2.0-0")
         .pip_install("torch==2.6.0", "numpy<2.3", "opencv-python-headless", "matplotlib", "ninja"))

@app.function(image=image, gpu="A10G", cpu=4.0, memory=24576, timeout=int(4.5 * 3600), volumes={"/data": vol})
def run(hours: float = 2.5, steps: int = 8000, ninj: int = 400):
    import os, shutil, subprocess, sys, time, glob
    t0 = time.time(); W = "/tmp/code"; shutil.copytree("/data/code", W, dirs_exist_ok=True); OUT = "/data/out_v3da"; os.makedirs(OUT, exist_ok=True)
    env = dict(os.environ, LS_NO_LOCK="1", LS_OUT=OUT + "/", LS_SR_KERNELS=W + "/sr_kernels.cu", LS_KERNEL_PYD="/nonexistent.pyd",
               LS_EYELASHNET_OURS=W + "/EyelashNet_ours", LS_EYELASHNET_PRE=W + "/EyelashNet_pretrained/best_model.pth", TORCH_EXTENSIONS_DIR="/tmp/torch_ext")
    subprocess.run(["nvidia-smi"]); print("masks", len(glob.glob("/data/ext/masks/*.jpg")), "pilot shards", len(glob.glob("/data/pilot/*.npz")), flush=True)
    r1 = subprocess.run([sys.executable, "-u", W + "/ls_train_mp.py", "--hours", str(hours), "--steps", str(steps), "--out", OUT, "--init", W + "/init",
                         "--workers", "3", "--bs", "8", "--render_dev", "cuda:0", "--train_dev", "cuda:0",
                         "--real", "/data/pilot", "--masks", "/data/ext/masks", "--floor_tex", "/data/ext/popeye_floor_tex.npz"], env=env, cwd=W)
    vol.commit()
    r2 = subprocess.run([sys.executable, "-u", W + "/ls_eval.py", "--n", "150", "--ninj", str(ninj), "--nfree", "20", "--figs", "6", "--weights", "latest"], env=env, cwd=W)
    vol.commit(); print(f"done: train rc {r1.returncode}, eval rc {r2.returncode}, {(time.time() - t0) / 3600:.2f} h", flush=True)
    return dict(train_rc=r1.returncode, eval_rc=r2.returncode, hours=(time.time() - t0) / 3600)

@app.local_entrypoint()
def main(hours: float = 2.5, steps: int = 8000, ninj: int = 400):
    print(run.remote(hours, steps, ninj))
