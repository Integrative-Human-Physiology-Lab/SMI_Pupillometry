"""lash line over time: per frame several candidate lines (own find + the line shapes of nearby frames, moved to the best height and refined a little), best path through the clip: good match, and the line may move but not suddenly change shape. found by Valentin 2026-12-30 (clip 1 frame 8 jumped 24 px).
keeps the old file as top_before_fix.npz"""
import sys,os,json,shutil,numpy as np,cv2;sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis");import lash_line as LL,lid_follow as LF
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));from lashdata import DATA;from concurrent.futures import ProcessPoolExecutor
O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/";N=DATA if DATA.endswith("/") else DATA+"/";M=N+"centreline/mark5/";x=np.arange(2.,772,4);X=np.arange(787.);LAM=.03
rd=lambda p:cv2.imread(p,0)[:,:787]
def usual():          # usual shape of the line at each lid height: median over the frames of all OTHER clips' own finds
    z=np.load(N+"blend/top_before_fix.npz");c={f:k for k,f in json.load(open(M+"frames.json"))};A=z["top"][:,x.astype(int)]/LF.S;C=np.array([c[int(f)] for f in z["f"]]);return A,C
def clip(a):
    c,F=a;UA,UC=usual();UA=UA[UC!=c];HH=UA[:,:len(x)//2].mean(1);SH=UA-HH[:,None]
    def typ(y):h=y[:len(x)//2].mean();d=np.abs(HH-h);k=np.argsort(d)[:40];return np.median(SH[k],0)
    q=LL.LashLine("D:/Komisaruk_Lab/Iris Study/WHISKERAS/gui_records_test2/BN_070622_LEFT_lid_clip2");p=np.array(q.P["top"][0])-[900,0];ref=LF.reference(rd(O+"centreline/mark5/f/42609.png"),x,LL.curve(p,x));T=[LF._stack(LF.prep(rd(M+f"f/{f}.png")),ref["xs"]/LF.S) for f in F];ma=lambda t,y:float((LF._at(t,y)*ref["prof"]).sum(1).mean())
    own=[LF.find(ref,rd(M+f"f/{f}.png"))[0]/LF.S for f in F];C=[]
    for i,t in enumerate(T):
        K=[own[i]]
        for j in range(max(0,i-6),min(len(F),i+7)):
            if j==i:continue
            s=own[j]-own[j].mean();h=np.arange(own[j].min()*0+15,250,1.);h=h[(h+s.min()>1)&(h+s.max()<LF.prep(rd(M+f"f/{F[i]}.png")).shape[0]-2)] if j==i else h;m=[ma(t,h0+s) for h0 in h];y=LF._pass(t,ref,h[int(np.argmax(m))]+s,4,.15);K.append(y)
        for h0 in np.unique(np.r_[[k[:len(x)//2].mean() for k in K]].round()):K.append(LF._pass(t,ref,typ(np.full(len(x),h0))+h0,5,.15))
        U=[]
        for y in K:
            if all(np.abs(y-u).max()>1 for u in U):U.append(y)
        C.append(U)
    sc=[[ma(t,y) for y in U] for t,U in zip(T,C)]
    def bend(a,b):d=a-b;return np.minimum(np.abs(d-np.median(d)),6).mean()          # change of shape, quarter px
    sc=[[v-.02*bend(y,typ(y)) for v,y in zip(V,U)] for V,U in zip(sc,C)]
    A=np.array(sc[0]);B=[]
    for i in range(1,len(F)):
        W=np.array([[A[k]-LAM/(1+abs(np.median(u-v))/2)*bend(u,v) for k,u in enumerate(C[i-1])] for v in C[i]]);B.append(W.argmax(1));A=W.max(1)+sc[i]
    k=int(A.argmax());pth=[k]
    for b in B[::-1]:k=int(b[k]);pth.append(k)
    pth=pth[::-1];return c,[(f,np.interp(X,x,C[i][pth[i]]*LF.S),sc[i][pth[i]]) for i,f in enumerate(F)]
if __name__=="__main__":
    P=N+"blend/top.npz";bk=N+"blend/top_before_fix.npz"
    if not os.path.exists(bk):shutil.copy(P,bk)
    old=np.load(bk);OT={int(f):t for f,t in zip(old["f"],old["top"])};FR=json.load(open(M+"frames.json"));cs=sorted({c for c,_ in FR})
    with ProcessPoolExecutor(8) as ex:R=dict(ex.map(clip,[(c,[f for k,f in FR if k==c]) for c in cs]))
    T={f:t for c in cs for f,t,_ in R[c]};m={f:v for c in cs for f,_,v in R[c]};out=sys.argv[1] if len(sys.argv)>1 else "top.npz";np.savez(N+"blend/"+out,f=[f for _,f in FR],top=np.array([T[f] for _,f in FR]),match=[m[f] for _,f in FR]);S_=[]
    def kink(D,F):h=[D[f] for f in F];return sum(max(np.abs((b-a)-np.median(b-a)).max(),0)>25 and max(np.abs((d-b)-np.median(d-b)).max(),0)>25 for a,b,d in zip(h,h[1:],h[2:]))
    for c in cs:
        F=[f for k,f in FR if k==c];h0=np.array([OT[f].mean() for f in F]);h1=np.array([T[f].mean() for f in F]);fl=lambda h:int(((np.abs(np.diff(h)[:-1])>10)&(np.abs(np.diff(h)[1:])>10)&(np.diff(h)[:-1]*np.diff(h)[1:]<0)).sum());print("clip %d: one-frame jumps there and back %d -> %d | shape kinks %d -> %d | frames changed >5 px %d | lowest %d -> %d px"%(c+1,fl(h0),fl(h1),kink(OT,F),kink(T,F),(np.abs(h0-h1)>5).sum(),h0.max(),h1.max()))
        r=[]
        for i in np.linspace(3,len(F)-3,8).astype(int):
            f=F[i];b=cv2.cvtColor(rd(M+f"f/{f}.png"),8)
            for D,col,w in((OT,(60,60,255),3),(T,(0,220,255),4)):cv2.polylines(b,[np.int32(np.c_[X,D[f]])],False,col,w)
            r.append(cv2.resize(b,(196,270),interpolation=cv2.INTER_AREA))
        S_.append(np.hstack(r))
    cv2.imwrite(N+"blend/topfix.png",np.vstack(S_));print("TOPDONE")
