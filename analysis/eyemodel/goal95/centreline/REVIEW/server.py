# Local review page for followed lashes. This computer only. verdicts.json: Valentin's answers; history.jsonl: every change; live.json: what is on screen
import json,os,time,threading,sys
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
HERE=os.path.dirname(os.path.abspath(__file__));M5=LD.MARK5;sys.path.insert(0,LD.CODE+'mark5');os.chdir(M5);import views;os.chdir(HERE)
D=os.environ.get('REVIEW_DIR',LD.DATA+'centreline/review');PORT=int(os.environ.get('REVIEW_PORT','8772'));LK=threading.Lock();HOSTS={f"127.0.0.1:{PORT}",f"localhost:{PORT}"}
def rd(n,d):
    try:return json.load(open(os.path.join(D,n),encoding="utf8"))
    except FileNotFoundError:return d
def wr(n,o):
    p=os.path.join(D,n)
    with open(p+".tmp","w",encoding="utf8") as h:json.dump(o,h);h.flush();os.fsync(h.fileno())
    for i in range(20):
        try:os.replace(p+".tmp",p);return
        except PermissionError:time.sleep(.05)
    raise OSError("could not write "+n)
class H(BaseHTTPRequestHandler):
    def log_message(s,*a):pass
    def out(s,b,t="application/json",c=200,cache="no-store"):
        s.send_response(c);s.send_header("Content-Type",t);s.send_header("Content-Length",str(len(b)));s.send_header("Cache-Control",cache);s.end_headers();s.wfile.write(b)
    def do_GET(s):
        if s.headers.get("Host") not in HOSTS:return s.out(b"{}",c=403)
        p=s.path.split("?")[0]
        if p=="/":return s.out(open(os.path.join(HERE,os.environ.get('REVIEW_PAGE','page.html')),"rb").read(),"text/html; charset=utf-8")
        if p=="/data.json":return s.out(open(LD.DATA+'centreline/review/data.json','rb').read())
        if p=="/verdicts":
            with LK:return s.out(json.dumps(rd("verdicts.json",{})).encode())
        if p=="/views":return s.out(json.dumps(views.LIST).encode())
        w=p.split("/")
        if len(w)==4 and w[1]=="v" and w[2] in views.KEYS and w[3][:-4].isdigit() and int(w[3][:-4]) in views.IX:
            try:return s.out(views.png(w[2],int(w[3][:-4])),"image/png",cache="max-age=600")
            except Exception as e:return s.out(json.dumps({"error":str(e)}).encode(),c=500)
        s.out(b"{}",c=404)
    def do_POST(s):
        if s.headers.get("Host") not in HOSTS or s.headers.get("X-Mark")!="1":return s.out(b"{}",c=403)
        n=int(s.headers.get("Content-Length") or 0)
        if n>200000:return s.out(b"{}",c=413)
        o=json.loads(s.rfile.read(n))
        with LK:
            if s.path=="/verdict":
                v=rd("verdicts.json",{});k=str(o["key"])[:200]
                if o["value"] is None:v.pop(k,None)
                else:v[k]=o["value"]
                wr("verdicts.json",v);open(os.path.join(D,"history.jsonl"),"a",encoding="utf8").write(json.dumps({**o,"at":time.time()})+"\n");return s.out(b"{}")
            if s.path=="/live":wr("live.json",{**o,"at":time.time()});return s.out(b"{}")
        s.out(b"{}",c=404)
print("review page on",PORT,flush=True);ThreadingHTTPServer(("127.0.0.1",PORT),H).serve_forever()
