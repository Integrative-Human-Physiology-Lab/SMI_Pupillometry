# clump K's lower edge followed to its real tip: cheapest path on the three evidence maps, frame by frame. Start = where the yellow lines 14/6 end their lower edge, end = found as the farthest point still supported
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from tridfit import *
from skimage.graph import MCP_Geometric
def em(n):
    S=0;M=[]
    for k in("lashnet","ucs","dark"):
        if k=="dark":R=ridge(n)/1.5
        else:v=cv2.imread("v/%s/%d.png"%(k,42608+n),0).astype(np.float32)/255;R=np.zeros((1080,1920),np.float32);R[:,900:900+v.shape[1]]=v[:,:1020];R=cv2.GaussianBlur(R,(0,0),1.2)
        M.append(np.clip(R,0,1))
    return M
F_=list(range(29,42));out={};T=[]
for n in F_:
    l=o.get(str(42608+n),{}).get("l") or []
    L={q["line"]:np.array(q["pts"]) for q in json.load(open("lines.json"))["lines"] if q["view"]=="clip2"} if not l else {q[0]:np.array(q[3]) for q in l}
    if 14 not in L:print(n,"no line 14");continue
    M=em(n);E=(M[0]+M[1]*1.2+M[2])/3.2;p=L[14];d=8;y0,x0=(p[len(p)//2]+[0,0])[::-1].astype(int);W=E[y0-d:y0+d,x0-d:x0+d];j=np.unravel_index(W.argmax(),W.shape);s=(y0-d+j[0],x0-d+j[1])
    x1=1676;C=1/(E+.03);C[:,:s[1]-3]=1e4;C[:,x1:]=1e4;C[772:,1610:]=1e4;m=MCP_Geometric(C);cu,_=m.find_costs([s])
    best=None
    for x in range(s[1]+20,x1,2):       # mean support of the last stretch must stay clear
        ys=np.arange(max(s[0]-60,0),min(s[0]+190,768 if x>1600 else 790));y=ys[np.argmin(cu[ys,x])];q=np.array(m.traceback((y,x)))[:,::-1].astype(float);v=at(E,q);tail=v[-20:].mean()
        if tail<.16:break
        best=q,v
    if best is None:print(n,"none");continue
    q,v=best;q=cv2.GaussianBlur(q.astype(np.float32),(1,0),3,borderType=cv2.BORDER_REPLICATE) if False else np.c_[np.convolve(np.pad(q[:,0],6,"edge"),np.ones(13)/13,"valid"),np.convolve(np.pad(q[:,1],6,"edge"),np.ones(13)/13,"valid")]
    ye=max((np.array(L[k])[:,0].max(),k) for k in(14,6,7,16,11) if k in L);tr={k:np.array(L[k])[np.argmax(np.array(L[k])[:,1])] for k in(18,12,19) if k in L}
    out[n]=rs(q,40).round(1).tolist();print(n,"tip",q[-1].round(0)-[900,0],"yellow ends x %d (line %d), K goes %.0f px further"%(ye[0]-900,ye[1],q[-1,0]-ye[0]),"support %.2f, last 20 px %.2f"%(v.mean(),v[-20:].mean()))
    if n in(30,31,34,37,39):
        a=cv2.cvtColor(cv2.resize(cv2.createCLAHE(3,(4,4)).apply(np.minimum(I[n-1],190))[(440 if n==8 else 540):(740 if n==8 else 840),1380:1690],None,fx=2.6,fy=2.6,interpolation=cv2.INTER_CUBIC),8);b=a.copy();of=np.array([1380,440 if n==8 else 540])
        cv2.polylines(b,[((q-of)*2.6).astype(int)],False,(74,224,255),2,cv2.LINE_AA)
        for k in(18,12,19):
            if k in L:cv2.polylines(b,[((np.array(L[k])-of)*2.6).astype(int)],False,(217,122,255),1,cv2.LINE_AA)
        for z,t in((a,"raw"),(b,"K edge")):cv2.putText(z,"frame %d %s"%(n,t),(8,26),0,.8,(80,255,255),2)
        T.append(np.vstack([a,b]))
json.dump(out,open("detect/ktip.json","w"));cv2.imwrite("nets/chk.png",np.hstack(T))
