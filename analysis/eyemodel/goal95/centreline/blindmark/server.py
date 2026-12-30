# Local marking page. This computer only (127.0.0.1). Marks: marks.json; every change: history.jsonl; what is on screen: live.json; my message: claude.json
import json,os,time,threading,mimetypes
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import sys
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
M5=LD.MARK5;sys.path.insert(0,LD.CODE+'mark5');H0=os.getcwd();os.chdir(M5);import views;os.chdir(H0)
views.LIST=[q for q in views.LIST if q[0] in('raw','local','log','flat')];views.KEYS={q[0] for q in views.LIST}   # plain picture changes only, no lines or nets
HERE=os.path.dirname(os.path.abspath(__file__));D=os.environ.get('BLIND_DIR',LD.DATA+'centreline/blindmark');PD=LD.DATA+'centreline/blindmark';PORT=int(os.environ.get('BLIND_PORT','8771'));LK=threading.Lock();HOSTS={f"127.0.0.1:{PORT}",f"localhost:{PORT}"}
import re
def page():      # page code from the repo, measured data and marks written into it from the data folder
    s=open(os.path.join(HERE,"page.html"),"rb").read();return re.sub(rb"/\*@data:(\w+)\*/",lambda m:open(os.path.join(PD,"page_data",m.group(1).decode()+".txt"),"rb").read(),s)
def rd(n,d):
    try:return json.load(open(os.path.join(D,n),encoding="utf8"))
    except FileNotFoundError:return d
def wr(n,o):
    p=os.path.join(D,n);t=p+".tmp"
    with open(t,"w",encoding="utf8") as h:json.dump(o,h);h.flush();os.fsync(h.fileno())
    for i in range(20):
        try:os.replace(t,p);return
        except PermissionError:time.sleep(.05)      # a reader has it open (Windows)
    raise OSError("could not write "+n)
class H(BaseHTTPRequestHandler):
    def out(s,b,t="application/json",c=200,cache="no-store"):
        s.send_response(c);s.send_header("Content-Type",t);s.send_header("Content-Length",str(len(b)));s.send_header("Cache-Control",cache);s.end_headers();s.wfile.write(b)
    def ok(s):
        if s.headers.get("Host") in HOSTS:return True
        s.out(b"{}",c=403)
    def do_GET(s):
        if not s.ok():return
        p=s.path.split("?")[0]
        if p=="/":return s.out(page(),"text/html; charset=utf-8")
        if p=="/marks":
            with LK:return s.out(json.dumps(rd("marks.json",{})).encode())
        if p=="/chat":
            with LK:
                try:return s.out(json.dumps([json.loads(l) for l in open(os.path.join(D,"chat.jsonl"),encoding="utf8") if l.strip()]).encode())
                except FileNotFoundError:return s.out(b"[]")
        if p=="/claude":return s.out(json.dumps(rd("claude.json",{})).encode())
        if p in("/frames.json","/lines.json","/geom.json","/motion.json"):
            
            if p=="/motion.json":return s.out(b"{}",c=404)
            if p=="/lines.json":return s.out(b'{"lines":[],"lid":{},"tracks":{},"shapes":{}}')
            return s.out(open(os.path.join(M5,p[1:]),"rb").read())
        q=p[3:-4]
        if p.startswith("/f/") and p.endswith(".png") and q.isdigit() and os.path.exists(os.path.join(M5,"f",q+".png")):return s.out(open(os.path.join(M5,"f",q+".png"),"rb").read(),"image/png",cache="max-age=86400")
        if p=="/views":return s.out(json.dumps(views.LIST).encode())
        w=p.split("/")
        if len(w)==4 and w[1]=="v" and w[2] in views.KEYS and w[3][:-4].isdigit() and int(w[3][:-4]) in views.IX:
            try:return s.out(views.png(w[2],int(w[3][:-4])),"image/png",cache="max-age=600")
            except Exception as e:return s.out(json.dumps({"error":str(e)}).encode(),c=500)
        s.out(b"{}",c=404)
    def do_POST(s):
        if not s.ok():return
        n=int(s.headers.get("Content-Length") or 0)
        if s.headers.get("X-Mark")!="1" or n>4_000_000:return s.out(b"{}",c=403)
        try:
            o=json.loads(s.rfile.read(n))
            if s.path=="/live":
                o["at"]=time.time()
                if "traced" in o:              # tabs still running an older page are ignored
                    with LK:wr("live.json",o)
            elif s.path=="/chat":
                r={k:o.get(k) for k in("text","frame","clip","shows","sel")};r["text"]=str(r["text"])[:2000]
                with LK,open(os.path.join(D,"chat.jsonl"),"a",encoding="utf8") as h:h.write(json.dumps({"who":"valentin","at":time.time(),**r})+"\n")
            elif s.path=="/mark":
                i=str(o["id"])
                with LK:
                    m=rd("marks.json",{})
                    with open(os.path.join(D,"history.jsonl"),"a",encoding="utf8") as h:h.write(json.dumps({"at":time.time(),**o})+"\n")
                    if o.get("item") is None:m.pop(i,None)
                    else:m[i]=o["item"]
                    wr("marks.json",m)
            else:return s.out(b"{}",c=404)
            s.out(b'{"ok":1}')
        except Exception as e:s.out(json.dumps({"error":str(e)}).encode(),c=500)
    def log_message(s,*a):pass
class S(ThreadingHTTPServer):allow_reuse_address=False;daemon_threads=True
print("http://127.0.0.1:%d"%PORT,flush=True);S(("127.0.0.1",PORT),H).serve_forever()
