# fair motion test: streak(f) = learned shape + shadow place of ONE lash point at height h (h = 0: the lash's own picture place = a blurred lash / glued). which h predicts the unseen half best?
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,fan_eye as E,shadow_heights as SH;from who_casts_lib import dist;import gaze
E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0];B=pickle.load(open("detect/streak14.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];LD=pickle.load(open("detect/layer_data.pkl","rb"));F=sorted(B);AX=dict(zip(F,gaze.clip_axes(0,F)));H=np.r_[0,np.arange(.25,9.01,.25)];L=np.array(E.G["L"]["near"],float);rng=np.random.default_rng(0)
def miss(ref,a,b):
    a=[f for f in a if f in ref];b=[f for f in b if f in ref];S=np.mean([B[f]-ref[f] for f in a],0);return np.array([dist(B[f],S+ref[f]) for f in b])
half=[F[:len(F)//2],F[len(F)//2:]];print("lash point | miss px at h=0, best h: miss | profile h 0 1 2 3 4 5 6 8");out=[]
for k in V:
    P={f:SH.rs(V[k][f] if V[k][f][0,1]<=V[k][f][-1,1] else V[k][f][::-1]) for f in F if f in V[k]}
    if min(sum(f in P for f in h) for h in half)<6:continue
    for j in(8,12,16,20):
        M=[]
        for h in H:
            if h==0:ref={f:p[j] for f,p in P.items()}
            else:
                q=SH.cast(E.lift(np.array([p[j] for p in P.values()]),np.full(len(P),h)),L,np.array([AX[f] for f in P]));ref={f:x for f,x in zip(P,q) if x[0]>-900}
            M.append(np.r_[miss(ref,*half),miss(ref,*half[::-1])] if min(sum(f in ref for f in h_) for h_ in half)>=6 else np.full(2,np.nan))
        m=np.array([x.mean() for x in M]);b=np.nanargmin(m);out.append((m[b],k,j,H[b],m[0],m,M[0],M[b]))
out.sort(key=lambda x:x[0])
for o in out[:12]:print(o[1],o[2],"| h=0 %.2f | best h %.2f: %.2f |"%(o[4],o[3],o[0]),np.round(np.interp([0,1,2,3,4,5,6,8],H,o[5]),2))
A=np.array([o[5] for o in out if o[1] in("50006:12","50006:14","50006:15","50006:18")]);print("four likely casters, median profile",dict(zip(H[::2],np.round(np.nanmedian(A,0)[::2],2))))
lid=lambda f:np.asarray(LD[f]["lid"],float)[400];print("measured: streak move (dx, dy) per px of lid opening:",[np.round(np.polyfit([lid(f) for f in F],[B[f][10][i] for f in F],1)[0],3) for i in(0,1)])
for k in("50006:12","50006:14","50006:15"):
    P={f:SH.rs(V[k][f] if V[k][f][0,1]<=V[k][f][-1,1] else V[k][f][::-1]) for f in F if f in V[k]};x=[lid(f) for f in P]
    for h in(0,2,4,6):q=np.array([p[16] for p in P.values()]) if h==0 else SH.cast(E.lift(np.array([p[16] for p in P.values()]),np.full(len(P),h)),L,np.array([AX[f] for f in P]));g=q[:,0]>-900;print("  ",k,"h",h,[np.round(np.polyfit(np.array(x)[g],q[g,i],1)[0],3) for i in(0,1)])
