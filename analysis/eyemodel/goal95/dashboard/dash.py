# Plan dashboard, this computer only (127.0.0.1:8766). plan.json is written by Claude; machine numbers and trainings are read live. read only
import json,os,re,subprocess,threading,time
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
HERE=os.path.dirname(os.path.abspath(__file__));D=LD.DATA+"dashboard";N="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet";M={"cpu":None,"ram":None,"gpu":None,"kaggle":"checking","jobs":[]};NW=0x08000000
def run(c,t=25,env=None):
    try:return subprocess.run(c,capture_output=True,text=True,timeout=t,creationflags=NW,env=env,encoding="utf8",errors="replace").stdout.strip()
    except Exception:return ""
def fast():
    while True:
        g=run(["nvidia-smi","--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total","--format=csv,noheader,nounits"])
        try:M["gpu"]=[int(float(v)) for v in g.split(",")]
        except Exception:M["gpu"]=None
        p=run(["powershell","-NoProfile","-Command","$o=Get-CimInstance Win32_OperatingSystem;$c=(Get-CimInstance Win32_Processor).LoadPercentage;$j=@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\"|%{if($_.CommandLine -match 'detect[/\\\\]([A-Za-z0-9_]+)\\.py'){$Matches[1]}}|Sort-Object -Unique);@{c=$c;f=$o.FreePhysicalMemory;t=$o.TotalVisibleMemorySize;j=$j}|ConvertTo-Json -Compress"])
        try:q=json.loads(p);M["cpu"]=q["c"];M["ram"]=round(100*(1-q["f"]/q["t"]));j=q["j"];M["jobs"]=[x for x in ([j] if isinstance(j,str) else j or []) if x!="watch"]
        except Exception:pass
        time.sleep(6)
def slow():
    k="D:/Komisaruk_Lab/Iris Study/TOOLS/kaggle_venv/Scripts/kaggle.exe";e=dict(os.environ,PYTHONUTF8="1")
    while True:
        m=re.search(r"username: *(\S+)",run([k,"config","view"],60,e));s=run([k,"kernels","status",m.group(1)+"/lash-clip-synthetic"],60,e) if m else "";q=re.search(r"Status\.([A-Z_]+)",s);M["kaggle"]={"QUEUED":"waiting for a machine","RUNNING":"running","COMPLETE":"finished","ERROR":"failed"}.get(q.group(1),q.group(1).lower()) if q else "unknown";time.sleep(240)
def train():
    o=[]
    for t,f,mi in(("First finder","modal.log",90),("Finder with skin","modal2.log",90),("Finder with your recorder's compression","modal3.log",40)):
        try:s=open(os.path.join(N,f),encoding="utf8",errors="replace").read()
        except OSError:continue
        v=re.findall(r"step \d+, ([\d.]+) min",s);end="END step" in s;m=float(v[-1]) if v else 0;age=time.time()-os.path.getmtime(os.path.join(N,f));o.append({"t":t,"where":"Modal","p":100 if end else min(99,round(100*m/mi)),"s":"finished" if end else "running, about %d min left"%max(1,round(mi-m-age/60)) if age<900 else "no news for %d min"%(age/60)})
    try:l=open(os.path.join(N,"tricks_train.log"),encoding="utf8",errors="replace").read()
    except OSError:l=""
    for t,k in(("Finder, plain (comparison)","plain"),("Finder, fine lines","fine"),("Finder, mixed strengths","strengths"),("Finder, easy to hard","mixing"),("Finder with lash shadows and your recorder","shadow264")):   # trainings on this card, one after another
        v=re.findall(k+r" step (\d+) of (\d+)",l);end="END "+k in l;on=("lash finder "+k+")" in l) or ("shadow264 "+k+")" in l);o.append({"t":t,"where":"this card","p":100 if end else round(100*int(v[-1][0])/int(v[-1][1])) if v else 0,"s":"finished" if end else "failed" if "FAILED "+k in l else "running" if on else "waiting its turn"})
    o.append({"t":"Video finder (7 frames)","where":"Kaggle","p":None,"s":M["kaggle"]});return o
def pj():
    try:return json.load(open(os.path.join(D,"proof.json"),encoding="utf8"))
    except (OSError,ValueError):return {}
def pfiles():return sorted({f for o in pj().values() for f in o["code"]+o["files"]})
def proof():
    L={f:i for i,f in enumerate(pfiles())};g=lambda F:[[os.path.basename(f),L[f]] for f in F];return {k:dict(o,code=g(o["code"]),files=g(o["files"])) for k,o in pj().items()}
class H(BaseHTTPRequestHandler):
    def out(s,b,t,c=200):s.send_response(c);s.send_header("Content-Type",t);s.send_header("Content-Length",str(len(b)));s.send_header("Cache-Control","no-store");s.end_headers();s.wfile.write(b)
    def do_GET(s):
        if s.headers.get("Host") not in("127.0.0.1:"+os.environ.get("DASH_PORT","8766"),"localhost:"+os.environ.get("DASH_PORT","8766")):return s.out(b"",  "text/plain",403)
        if s.path=="/":return s.out(open(os.path.join(HERE,"index.html"),"rb").read(),"text/html; charset=utf-8")
        if s.path=="/state":
            p=json.load(open(os.path.join(D,"plan.json"),encoding="utf8"));p["updated"]=time.strftime("%H:%M",time.localtime(os.path.getmtime(os.path.join(D,"plan.json"))));return s.out(json.dumps({"plan":p,"tricks":json.load(open(os.path.join(D,"tricks.json"),encoding="utf8")),"proof":proof(),"m":M,"train":train(),"at":time.strftime("%H:%M:%S")}).encode(),"application/json")
        m=re.fullmatch(r"/proof/(\d+)",s.path)      # only files listed in proof.json, by number
        if m:
            L=pfiles();i=int(m[1])
            if i<len(L) and os.path.exists(L[i]):
                p=L[i];b=p.rsplit(".",1)[-1].lower()
                if b in("png","jpg"):return s.out(open(p,"rb").read(),"image/"+("png" if b=="png" else "jpeg"))
                if b in("pkl","npz","npy","mp4","avi"):return s.out(("data file, open it with python:\n%s\n%d kB, saved %s"%(p,os.path.getsize(p)//1024,time.ctime(os.path.getmtime(p)))).encode(),"text/plain; charset=utf-8")
                return s.out((p+"\n\n").encode()+open(p,"rb").read(),"text/plain; charset=utf-8")
        s.out(b"","text/plain",404)
    def log_message(s,*a):pass
if __name__=="__main__":
    for f in(fast,slow):threading.Thread(target=f,daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1",int(os.environ.get("DASH_PORT","8766"))),H).serve_forever()
