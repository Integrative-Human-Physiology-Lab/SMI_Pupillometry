import subprocess,sys,os;from concurrent.futures import ThreadPoolExecutor as T
def r(a):
    c,k=a;return a,subprocess.run([sys.executable,"-W","ignore","sub/detect/fan_eye.py",str(c)],env=dict(os.environ,KM=str(k)),capture_output=True,text=True)
with T(3) as p:R=dict(p.map(r,[(c,k) for c in(1,5,2,3) for k in(0,.5,1)]))
for (c,k),v in R.items():
    L=[l.strip() for l in v.stdout.splitlines()];h=[l.split("frames, ")[1] for l in L if l.startswith("HIDDEN")];t=min((float(l.split("train miss ")[1].split()[0]) for l in L if "train miss" in l),default=-1);print("clip",c,"turning",k,"| training miss %.2f |"%t," | ".join(" ".join(x.split()) for x in h) or v.stderr[-300:])
