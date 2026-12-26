"""clip3_high and the steps between -> high_lines.pkl (rule: PREREG_high.json)"""
import gc_highroute as RO
from gc_highroute import *
import gc_rawpos as RP
from gc_online import prof
from scipy.ndimage import uniform_filter1d
hb=ap(rt["42957 to 42959 direct"],BAND); big=np.zeros((1080,1920),np.uint8); cv2.fillPoly(big,[np.round(hb).astype(np.int32)],1); big=cv2.dilate(big,np.ones((51,51),np.uint8)); M=np.load(OUT+"stack_Kh.npz")["mask"]
T=[lines(f"H{k}_h{k}",[HX,HY]) for k in (1,2)]; d=pickle.load(open(OUT+"trace_KH_h.pkl","rb")); K={}
for n,P in HL.items():
    q=P-[HX,HY]; pr=prof(I,q); on=(pr[:,2]*(np.abs(pr[:,0])<=1.5)).sum()/pr[:,2].sum(); gl=1-M[q[:,1].round().astype(int).clip(0,HH2-1),q[:,0].round().astype(int).clip(0,HW-1)].mean(); inb=big[P[:,1].round().astype(int),P[:,0].round().astype(int)].mean(); hd=[min(float(np.median(seg_dist(P,p)[0])) for _,p in t) for t in T]
    if on>=.5 and gl<.25 and inb>.7 and max(hd)<=2: K[n]=dict(P=P,on=float(on),half=max(hd),con=float(np.median(d["con"][n])))
print("high lines",len(HL),"kept",len(K),sorted(K))
# numbers of the low lines
J=json.load(open(OUT+"clump_lines.json")); V=json.load(open(OUT+"lash_track/valentin_ids.json")); LN={}
own=match(H[42955],hp(clean(raw(2,42954))[0]),BAND,(-14,14,-14,14),1)[0][1]
for n,P in L.items():
    if len(P)<15: continue
    c=[(float(np.median(seg_dist(ap(own,P),np.array(l["views"]["clip3"]["xy"]))[0])),l["line"]) for l in J["lines"] if l["views"]["clip3"].get("xy") and l["views"]["clip3"]["id"] is not None]; b=min(c); LN[n]=b[1] if b[0]<=2 else None
for nm,key in (("A","A_own_lash"),("8","X_is_4")):
    v=resample(np.array(V[key])); c=sorted((float(np.median(seg_dist(P,v)[0])),n,len(P)) for n,P in L.items())[:4]; print("Valentin's",nm,"<- low lines",[(round(a,1),n,k,LN.get(n)) for a,n,k in c])
def beside(P,Q): dd,_=seg_dist(P,Q); e=np.minimum(np.linalg.norm(P-Q[0],axis=1),np.linalg.norm(P-Q[-1],axis=1)); k=(dd<e-1e-6)|(dd<2); return (float(np.median(dd[k])),float(k.mean())) if k.sum()>=8 else (99.,0.)
res={}
for n,P in L.items():
    w=[]
    for r,A in rt.items():
        c=sorted((a,k) for k,x in K.items() for a,o in [beside(ap(A,P),x["P"])] if o>=.5)
        if c and c[0][0]<=4 and (len(c)<2 or c[0][0]<.5*c[1][0]): w.append(c[0])
        else: w.append((round(c[0][0],1) if c else None,None))
    ks=[k for _,k in w if k is not None]; b=max(set(ks),key=ks.count) if ks else None
    if ks: print("low",n,"(clump",LN.get(n),") ->",[(round(a,1) if a is not None else None,k) for a,k in w],"SUPPORTED" if ks.count(b)>=3 else "")
    if ks and ks.count(b)>=3: res[n]=b
# raw frames, with my own step motions instead of the clump maps
class MyMap:
    def __init__(s,A): s.A=A
    def __call__(s,p): return ap(s.A,p)
    def inv(s,y): return ap(inv(s.A),y)
one=np.array([[1,0,0],[0,1,0]],float); hbb=ap(rt["42957 to 42959 direct"],BAND); MM={}
for f in range(42959,42970): MM["h",f]=MyMap(one if f==42966 else match(H[42966],H.setdefault(f,hp(clean(raw(2,f))[0])),hbb,(-40,40,-12,60),3)[0][1])
for f in range(42953,42959): MM["l",f]=MyMap(one if f==42955 else match(H[42955],H.setdefault(f,hp(clean(raw(2,f))[0])),BAND,(-20,20,-25,14),3)[0][1])
OUTR=dict(K=K,res=res,LN=LN,raw={},MM={k:v.A for k,v in MM.items()},low=L)
for g,tr,o,sel,frs in (("h","H_h",(HX,HY),sorted(K),range(42963,42970)),("l","L_l",(1290,400),sorted(L),range(42953,42958)),("hs","H_h",(HX,HY),sorted(K),range(42959,42963)),("ls","L_l",(1290,400),sorted(L),range(42956,42959))):
    D=pickle.load(open(OUT+f"trace_K{tr}.pkl","rb")); D=dict(C=D["C"][sel],par={k:v[sel] for k,v in D["par"].items()}); RP.X0,RP.Y0=o; RP.GR=dict(RP.GR); RP.GR[g]=(2,frs); RP.Map=lambda c,f,g=g[0]:MM[g,f]; r=RP.measure(D,g,list(frs)); r["ids"]=[sel[i] for i in r["keep"]]; r["o"]=o; OUTR["raw"][g]=r; s=np.concatenate([np.nanstd(q,0) for q in r["off"]]); print(g,"lines",len(r["P"]),"frame sd median",np.nanmedian(s).round(2),"mean shift",np.nanmedian(np.abs(np.concatenate([np.nanmean(q,0) for q in r["off"]]))).round(2),"missing",np.isnan(np.concatenate([q.ravel() for q in r["off"]])).mean().round(2),flush=True)
pickle.dump(OUTR,open(OUT+"high_lines.pkl","wb"))
S=3; cv2.imwrite(OUT+"REVIEW/_kept.png",np.hstack([pan(I,0,30,394,290,S,ttl="42966"),pan(I,0,30,394,290,S,[(k,x["P"]-[HX,HY]) for k,x in K.items()])]))
