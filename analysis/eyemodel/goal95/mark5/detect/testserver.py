# private copy of the marking page on port 8766: reads everything from the page folder, writes nothing (marks, live state and chat are dropped)
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))));import lashdata as LD
import os,sys;D_=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));sys.path.insert(0,D_);os.chdir(LD.MARK5)
s=open(os.path.join(D_,"server.py"),encoding="utf8").read().replace("PORT=8765","PORT=8766").replace('"page.html"','os.environ.get("PAGE","page.html")');i=s.index("    def do_POST(s):");j=s.index("    def log_message(");s=s[:i]+"    def do_POST(s):\n        s.rfile.read(int(s.headers.get('Content-Length') or 0));s.out(b'{\"ok\":1}')\n"+s[j:]
exec(compile(s,"server.py","exec"),{"__name__":"__main__","__file__":os.path.join(D_,"server.py")})
