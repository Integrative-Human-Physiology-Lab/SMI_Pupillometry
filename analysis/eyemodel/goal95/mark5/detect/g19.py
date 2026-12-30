import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from f2c import *
F=42627;L=json.load(open("lines.json"));B={l["line"]:np.array(l["pts"])-[900,0] for l in L["lines"] if l.get("view")=="clip2_f19"}
a=cv2.GaussianBlur(np.log(np.minimum(im(F),170).astype(np.float32)+8),(0,0),1.5);t=settle([(608,806),(625,813),(645,816),(665,817),(690,818)],a-.8*nt(F))
G={65:B[36],66:np.vstack([B[37],settle([(592,806),(606,811),(622,814)],a-.8*nt(F))]),67:np.vstack([B[38][:-1],t])}
L["lines"]=[l for l in L["lines"] if not(l.get("edge") and l["frame"]==F)]
for n,q in G.items():L["lines"].append(dict(line=n,n=str(n),view="clip2_open",frame=F,only=1,edge=1,pts=[[round(float(x)+900,1),round(float(y),1)] for x,y in q]))
json.dump(L,open("lines_new.json","w"))
z=2.6;x0,y0=400,620;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(F),170)),8)[y0:y0+230,x0:x0+350],None,fx=z,fy=z,interpolation=2);e=u.copy()
for q in G.values():cv2.polylines(e,[((q-[x0,y0]+.5)*z).astype(np.int32)],0,(80,220,255),2,16)
cv2.imwrite("nets/chk.png",np.hstack([u,e]))
s=open("page.html",encoding="utf8").read();k="fn()>=42609&&fn()<=42626||fn()===42648";assert s.count(k)==1;s=s.replace(k,"fn()>=42609&&fn()<=42627||fn()===42648");open("page_new20.html","w",encoding="utf8").write(s)
import re;open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
