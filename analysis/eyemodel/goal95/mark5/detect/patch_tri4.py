import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from same_hair import curve,sub
from lineup import *
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/extend_before.py").read().split("G={")[0].split("B=json")[0]);src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/extend_before.py").read();ns=src[src.index("def snap"):src.index("G={")];exec(ns)
B=json.load(open("toolbox/test_before.json"));E0=json.load(open("detect/before_ext.json"));R="42616";D={};T3=json.load(open("detect/trident.json"))
for f in sorted(B):          # frames 4-11: shift, turn and stretch of all 7 lashes carries the long lines; then they settle on Curve network
    P=np.vstack([rs(B[R][k]) for k in B[f]])-[900,0];Q=np.vstack([rs(B[f][k]) for k in B[f]])-[900,0];M=np.linalg.lstsq(np.c_[P,np.ones(len(P))],Q,rcond=None)[0].T
    v=cv2.GaussianBlur(load("ucs",f).astype(np.float32)/255,(0,0),2.5);b=cv2.GaussianBlur(np.log(np.maximum(load("raw",f),15)-13).astype(np.float32),(0,0),2);v=2*v+2*np.clip(cv2.GaussianBlur(b,(0,0),9)-b,0,.5);d={"18":np.array(B[f]["68"])};lo=float(np.abs(P@M[:,:2].T+M[:,2]-Q).mean());s=[]
    for k,q in(("71","?"),("72","19")):c=sub(E0[R][k])@M[:,:2].T+M[:,2];x=snap(v,c,8);d[q]=x+[900,0];g=cv2.remap(v,x[:,0][None].astype(np.float32),x[:,1][None].astype(np.float32),1)[0];s.append(round(float((g>.3).mean()),2))
    print("frame",int(f)-42608,"carry misfit %.1f px, seen along its length ?/19:"%lo,s);D[f]={k:np.round(rs(q,30),1).tolist() for k,q in d.items()}
h=json.load(open("detect/long.json"))["long, behind K (start length 110)"]
for f,t in T3.items():
    n=int(f)-42608;D[f]={k:t[k] for k in("18","?","19")}
    for i,k in enumerate(("18","?","19")):
        c=curve(k,True,h["L"][i],h["a"][i],h["b"][i],0,n);m=np.hypot(*(c-sub(t[k])[-1]).T).argmin();D[f][k+"d"]=np.round(rs(c[max(m-1,0):],16)+[900,0],1).tolist()
json.dump(D,open("detect/trident_long.json","w"));p=open("page.html",encoding="utf8").read();a=p.index("T3=")+3;e=p.index(";function group(){",a);p=p[:a]+json.dumps(D,separators=(",",":"))+p[e:]
o="if(w.end)r+='<path d=\"M'+w.end.map(p=>un(p).join(' ')).join('L')+'\" stroke";assert p.count(o)==1
i=p.index(o);j=p.index("fill=\"none\"/>'",i)+len("fill=\"none\"/>'");seg=p[i:j];p=p[:i]+"for(const z of['18d','?d','19d'])"+seg.replace("w.end","w[z]")+p[j:]
p=p.replace("for(const q of g)r+=lab(q.p[23],q.n,'#ff7ad9')","for(const q of g)r+=lab(q.p[q.p.length-1],q.n,'#ff7ad9')")
open("page_new_tri4.html","w",encoding="utf8").write(p);open("detect/p.js","w",encoding="utf8").write(p[p.rindex("<script>")+8:p.rindex("</script>")]);open("_test/page.html","w",encoding="utf8").write(p.replace("function group(){","window.X={go:n=>go(ix(n))};function group(){",1))
