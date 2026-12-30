# which new lines (64-72) are the lashes of Valentin's clump (GL2)? compare in frames 4..11 where both exist
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from c2cast import *
import json
L=json.load(open("lines.json"))["lines"];G2=[8,7,11,17,14,2,16,6,1,15,23,26];old={q["line"]:q for q in L if q["view"]=="clip2" and q["line"] in G2};N={}
for q in L:
    if q["view"]=="clip2_open":N.setdefault(q["line"],{})[q["frame"]]=np.array(q["pts"],float)-[900,0]
def carry(q,f):
    p=np.array(q["pts"],np.float32)
    if f==42616:return p-[900,0]
    u,v=V.field(2*I2[42616]+1,p[:,:1],p[:,1:]);u,v=V.field(2*I2[f],u,v);return np.c_[u-900,v]
for f in(42613,42615,42618):
    A={k:carry(q,f) for k,q in old.items()};a=np.vstack(list(A.values()));print("frame",f-42608,"clump box",a.min(0).round(),a.max(0).round())
    for n in(64,65,66,70,68,71,72):
        p=N[n][f];e={k:float(np.median(np.hypot(*(p[:,None]-b[None]).transpose(2,0,1)).min(0))) for k,b in A.items()};s=sorted(e.items(),key=lambda t:t[1])[:3];print("  ",n,p[0].round().tolist(),p[-1].round().tolist(),"nearest clump lines",[(k,round(v,1)) for k,v in s])
