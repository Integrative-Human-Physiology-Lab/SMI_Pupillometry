# lash video viewer; the page reports what is on screen to now.json (Claude reads it, look.py draws it): http://127.0.0.1:8767 . source video is read only
import http.server,json,os,re,sys,time,threading,numpy as np,cv2
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
HERE=os.path.dirname(os.path.abspath(__file__));D=LD.DATA+"lashview";VID="C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622_V0215_20780207_165810_1.mp4";N0=49380;NF=24119;SZ=os.path.getsize(VID);NOW=os.path.join(D,"now.json");LK=threading.Lock();CL=threading.Lock()
os.chdir(LD.MARK5);sys.path.insert(0,LD.CODE+"mark5");import views as W
VW=[("raw","Raw"),("local","Local contrast"),("orient","Line direction"),("ridgew","Line width"),("hp","Fine detail"),("ridge","Dark lines"),("hat","Dark on bright"),("flat","Evened light"),("eyelashnet","Lash network (EyelashNet)"),("both","Lash network + finder"),("finder","Trained finder"),("findernew","Trained finder, new")];FR={};cap=cv2.VideoCapture(VID)
PTS=np.array(json.load(open(os.path.join(D,"pts.json"))))
def frame(f):   # jump near it, then name every frame by its own time stamp
    with LK:
        if f not in FR:
            i=f-N0
            for back in(3,65,130):
                cap.set(cv2.CAP_PROP_POS_FRAMES,max(0,i-back));j=-1
                while j<i:
                    ok,a=cap.read()
                    if not ok:break
                    ms=cap.get(cv2.CAP_PROP_POS_MSEC)/1000;j=int(np.abs(PTS-ms).argmin())
                    if j>=i-12:
                        if len(FR)>150:FR.pop(next(iter(FR)))
                        FR[N0+j]=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)[:,900:1860]
                if f in FR:break
        return FR[f].astype(np.float32)
W.im=frame
# the trained lash finder as one more view (Valentin, 12-29); runs on the processor, colour = direction like the Line direction view
import subprocess
EC="D:/Komisaruk_Lab/Iris Study/_cache_eln/";os.makedirs(EC,exist_ok=True);EP=[None];EL=threading.Lock()
def eln(f):       # EyelashNet runs in its own environment; every answer is kept on disk
    q=EC+f"{f}.png"
    with EL:
        if not os.path.exists(q):
            if EP[0] is None or EP[0].poll() is not None:EP[0]=subprocess.Popen(["D:/Komisaruk_Lab/Iris Study/TOOLS/EyelashNet/venv/Scripts/python.exe","-W","ignore",os.path.join(HERE,"eyelashnet.py"),"worker"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,cwd=D)
            t=EC+f"in_{f}.png";cv2.imwrite(t,frame(f).astype(np.uint8));EP[0].stdin.write(t+"|"+q+"\n");EP[0].stdin.flush();EP[0].stdout.readline();os.remove(t)
    return cv2.imread(q,0)
def view(k,f):
    if k=="eyelashnet":return eln(f)
    if k=="both":     # grey = lash network, colour = finder lines it supports; finder lines outside it dimmed
        a=eln(f);b=finder("findernew",f).astype(np.float32);w=cv2.GaussianBlur(cv2.dilate((a>40).astype(np.float32),np.ones((9,9))),(0,0),2)[...,None];g=np.repeat((a*.55)[...,None],3,2);return np.clip(np.maximum(g,b*(.3+.7*w)),0,255).astype(np.uint8)
    return finder(k,f) if k.startswith("finder") else W.make(k,f)
NT={};NL=threading.Lock();FC={};WT="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/"
def finder(k,f):
    p={"finder":"kaggle_clip_out/clip_t1.pt","findernew":"t2.pt"}[k];st=os.path.getmtime(WT+p)
    with NL:
        if (k,f,st) in FC:return FC[k,f,st]
        import torch
        if WT not in sys.path:sys.path.insert(0,WT)
        import clipnet as c;torch.set_num_threads(4)
        if NT.get(k,(0,))[0]!=st:n=c.ClipNet();n.load_state_dict(torch.load(WT+p,map_location="cpu",weights_only=True));NT[k]=(st,n.eval())
        q=cv2.resize(frame(f).astype(np.uint8),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA)[:648,:576];g=lambda z:np.log(z/(1-z))
        with torch.no_grad():m=NT[k][1](c.norm(torch.from_numpy(q.copy()).float()[None,None]/255).expand(1,7,-1,-1))[0,:12]
        m=torch.sigmoid(m-g(.15)+g(.3)).numpy();a=np.stack([m.argmax(0)*15,np.full(m.shape[1:],220),m.max(0)*255],-1).astype(np.uint8);o=cv2.resize(cv2.cvtColor(a,cv2.COLOR_HSV2BGR),(960,1080),interpolation=cv2.INTER_LINEAR)
        if len(FC)>60:FC.pop(next(iter(FC)))
        FC[k,f,st]=o;return o
class S(http.server.BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(s,*a):pass
    def out(s,b,t="application/json",c=200,h=()):
        s.send_response(c);s.send_header("Content-Type",t);s.send_header("Content-Length",str(len(b)));s.send_header("Cache-Control","no-store");[s.send_header(*x) for x in h];s.end_headers();s.wfile.write(b)
    def ok(s):return s.headers.get("Host","") in("127.0.0.1:"+os.environ.get("LASHVIEW_PORT","8767"),"localhost:"+os.environ.get("LASHVIEW_PORT","8767"))
    def do_GET(s):
        if not s.ok():return s.out(b"no","text/plain",403)
        p=s.path.split("?")[0]
        try:
            if p=="/":return s.out(open(os.path.join(HERE,"index.html"),"rb").read(),"text/html; charset=utf-8")
            if p=="/lines":return s.out(open(os.path.join(D,"lines.json"),"rb").read())
            if p=="/views":return s.out(json.dumps(VW).encode())
            if p=="/pts":return s.out(open(os.path.join(D,"pts.json"),"rb").read())
            m=re.fullmatch(r"/v/([a-z]+)/(\d+)\.png",p)
            if m and m[1] in dict(VW) and N0<=int(m[2])<N0+NF:return s.out(cv2.imencode(".png",view(m[1],int(m[2])),[1,1])[1].tobytes(),"image/png")
            if p=="/video":
                r=re.match(r"bytes=(\d+)-(\d*)",s.headers.get("Range","bytes=0-"));a=int(r[1]);b=min(int(r[2]) if r[2] else SZ-1,a+(1<<22)-1,SZ-1)
                if a>=SZ:return s.out(b"","text/plain",416)
                with open(VID,"rb") as f:f.seek(a);x=f.read(b-a+1)
                return s.out(x,"video/mp4",206,[("Content-Range",f"bytes {a}-{b}/{SZ}"),("Accept-Ranges","bytes")])
            s.out(b"not found","text/plain",404)
        except (ConnectionError,TimeoutError):pass
    def do_POST(s):
        n=int(s.headers.get("Content-Length",0));o=s.headers.get("Origin","")
        if not s.ok() or o not in("http://127.0.0.1:8767","http://localhost:8767") or s.path!="/now" or n>20000:return s.out(b"no","text/plain",403)
        q=json.loads(s.rfile.read(n));m={k:q.get(k) for k in("frame","view","lash","spots","playing","lines","box")};m["at"]=time.strftime("%H:%M:%S")
        with CL:
            open(NOW+".t","w",encoding="utf8").write(json.dumps(m));os.replace(NOW+".t",NOW)
        s.out(b"{}")
http.server.ThreadingHTTPServer(("127.0.0.1",int(os.environ.get("LASHVIEW_PORT","8767"))),S).serve_forever()
