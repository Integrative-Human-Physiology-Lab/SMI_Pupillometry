"""lash_synth/ls_train_driver.py -- run ls_train.py as several time-boxed chunks; each chunk is its own process (takes the GPU lock,
trains, checkpoints, exits and frees all VRAM), with a pause in between so the other GPU jobs can take the lock.
    python ls_train_driver.py --chunks 6 --minutes 20 [--pause 120] [extra ls_train args...]"""
import os, sys, time, subprocess, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--chunks", type=int, default=6); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--pause", type=float, default=120)
a, extra = ap.parse_known_args()
for k in range(a.chunks):
    print(time.strftime("%X"), f"chunk {k + 1}/{a.chunks}", flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, "ls_train.py"), "--minutes", str(a.minutes)] + extra)
    print(time.strftime("%X"), f"chunk {k + 1} exit {r.returncode}", flush=True)
    if r.returncode not in (0,): break
    if k + 1 < a.chunks: time.sleep(a.pause)
