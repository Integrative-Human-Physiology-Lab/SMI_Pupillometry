# sd_final with the lash detections we already have: lash network (EyelashNet) + curve network (UCS) + traced lashes where stored, then the old rule (very dark) for thick clumps
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import sd_final as F
from sd_label2 import *
GID={};OLD=F.parts;TRACED=True
def nets(f):
    r=lambda v:cv2.imread(f"v/{v}/{f}.png",0)[:,:787];return cv2.dilate(((r("lashnet")>60)|(r("ucs")>60)).astype(np.uint8),cv2.getStructuringElement(2,(7,7)))>0
def tr(f):
    c=lines(f);return np.zeros((1080,787),bool) if c is None else cv2.dilate(c.astype(np.uint8),cv2.getStructuringElement(2,(11,11)))>0
def parts2(g):
    q=OLD(g);f=GID[g.tobytes()[400000:400400]+bytes(str(int(g.sum())),"ascii")];q["lash"]=(q["lash"]|nets(f)|(tr(f) if TRACED else False))&~q["bad"];d=q["d"];k=(~q["bad"]&~q["lash"]).astype(np.float32);s=along(np.clip(d,-.05,.3),k,12,27);s[q["bad"]]=0;q["s"]=s;return q
F.parts=parts2
def run(ids,g):
    for f in ids:GID[g[f].tobytes()[400000:400400]+bytes(str(int(g[f].sum())),"ascii")]=f
    return F.run(ids,g)
if __name__=="__main__":
    import views as V
    ids=[f for c,f in V.L if c==4];g={f:np.ascontiguousarray(cv2.imread(f"f/{f}.png",0)[:,:787]) for f in ids}
    for tag,use in(("networks only (traced lashes kept as a test)",False),("with traced lashes",True)):
        TRACED=use;Q,O=run(ids,g);a=[];
        for f in FR:
            c=lines(f)
            if c is not None:c=c&~Q[f]["bad"];a.append((Q[f]["lash"][c].mean(),O[f][0][c].mean()))
        print(tag,"| traced points: lash %.0f %%, shadow %.0f %%"%tuple(100*np.mean(a,0)),"| K shadow area px (was ~16500): %.0f"%np.mean([O[f][0][480:720,100:260].sum() for f in FR]),flush=True)
    T=[]
    for f in(42709,42716,42721):
        a,b=F.draw(g[f],Q[f],O[f]);o=cv2.imread(f"v/shadowbelow/{f}.png")[:,:787];h=np.hstack([a[400:820],o[400:820],b[400:820]]);[cv2.putText(h,t,(8+787*i,410),0,.8,(80,255,255),2) for i,t in enumerate((f"clip 5 frame {f-42699}","before","now"))];T.append(h)
    cv2.imwrite("nets/chk.png",np.vstack(T))
