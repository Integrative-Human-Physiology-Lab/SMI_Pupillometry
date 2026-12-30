import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib,itertools
with contextlib.redirect_stdout(io.StringIO()):import light5 as Z
from light5 import *
M_=json.load(open('detect/bothlid.json'))['M2']
for f_,m_ in M_.items():RM[int(f_)]=Ro.from_rotvec(m_[:3]).as_matrix();TR[int(f_)]=np.array(m_[3:])
Z.AZ[:]=list(range(-84,85,6));Z.EL[:]=list(range(-60,77,6));base=dict(SP);ks=list(O4);R=[]
for p in itertools.permutations(range(4)):
    SP.clear();SP.update(base)
    for i,k in enumerate(ks):
        for f in(13,14,15,16,17):SP[k,f]=base[ks[p[i]],f]
    a=scan(FF);N=a[...,1];x=N.argmax();ok=np.where(a[...,0]<.1,N,-1);y=ok.argmax();g=lambda x:(Z.AZ[x//len(Z.EL)],Z.EL[x%len(Z.EL)]);R.append((round(float(N.max()),3),g(x),round(float(a[...,0].ravel()[x]),3),round(float(ok.max()),3),g(y),p))
    if p==(0,1,2,3):M0=a;real=R[-1]
print("real: best %s at %s (misfit %s mm) | with misfit < 0.1 mm: %s at %s"%real[:5]);o=sorted(R,key=lambda r:-r[0]);print("rank of the real order: %d of 24; with misfit < 0.1: %d of 24"%(1+[r[5] for r in o].index((0,1,2,3)),1+[r[5] for r in sorted(R,key=lambda r:-r[3])].index((0,1,2,3))));[print("  ",r) for r in o[:5]]
SP.clear();SP.update(base)
# leave one stripe out: does each of the other three point to the same light?
for k in ks:
    b=np.array([[ (lambda r:netscore(r[0],FF) if r[1]<.12 else 0)(solve(k,T+70*Ld(z,e),FF)) for e in Z.EL] for z in Z.AZ]);i=np.argsort(-b.ravel())[:4];print("stripe",k,"alone:",[(*((Z.AZ[x//len(Z.EL)],Z.EL[x%len(Z.EL)])),round(float(b.ravel()[x]),2)) for x in i])
bz=real[4]
for k in ks:C,r_=solve(k,T+70*Ld(*bz),FF);print("lash behind",k,"height mm in 16",view(C,16)[1][[0,7,13]].round(1).tolist(),"in 9",view(C,9)[1][[0,7,13]].round(1).tolist())
z=2;P=[]
for f in(9,16):
    y0=430 if f==9 else 310;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),190)),8)[y0:y0+260,240:600],None,fx=z,fy=z,interpolation=2);e=u.copy()
    for k,c_ in zip(ks,((120,230,120),(80,220,255),(255,190,90),(200,140,255))):
        C,_=solve(k,T+70*Ld(*bz),FF)
        for q,t in((np.array(O4[k][str(f)]),1),(view(C,f)[0],3)):cv2.polylines(e,[((q-[240,y0]+.5)*z).astype(np.int32)],0,c_,t,16)
    cv2.putText(u,"frame %d"%f,(6,22),0,.7,(80,255,255),2);P.append(np.hstack([u,e]))
cv2.imwrite("nets/chk_M2.png",np.vstack(P))
