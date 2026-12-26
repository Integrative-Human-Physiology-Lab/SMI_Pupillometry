"""arc A check of PREREG_joint_passage.json: Valentin's stroke at 42955 (never given to a fit) carried to 56291 by the map of the first bridge test. CPU only"""
import os; os.environ["CUDA_VISIBLE_DEVICES"]=""
import gc_common,mc2_gpu; mc2_gpu._held=mc2_gpu._held or True
from gc_routes import *
from gc_metric import seg_dist
from gc_clump import resample
from gc_bezsearch import pts as bz
import gc_pfollow as PF
V=json.load(open(OUT+"lash_track/valentin_ids.json")); a=resample(np.array(V["A_own_lash"],float)); h0=hop(42955,42957,BAND,(-15,15,-20,15)); a=ap(h0["A"],a+smp(h0["F"].astype(np.float32),a)); E=pickle.load(open(OUT+"events.pkl","rb"))[56293][0]; assert E["b"]==56291; a=ap(E["A"],a+smp(E["F"].astype(np.float32),a))-[1100,60]
pol=pickle.load(open(OUT+"pass_skin.pkl","rb"))["56291"]["pol"][56291].astype(np.float32); k=np.array([cv2.pointPolygonTest(pol,tuple(map(float,p)),True)>-8 for p in a]); a=a[k]; print("stroke inside the band",k.sum(),"of",len(k),"px, from",a[0].round(),"to",a[-1].round())
Rk=pickle.load(open(OUT+"pass_skin.pkl","rb"))["56291"]; out={}
for t in sys.argv[1:]:
    r=pickle.load(open(OUT+f"joint_{t}.pkl","rb")); f=min(r["frames"],key=lambda x:abs(x-56291)); P=[resample(bz(c,200)) for c in r["C"][:,r["frames"].index(f)]]; P=P if f==56291 else [PF.carry(p,f,56291,Rk) for p in P]
    q=[]
    for i,p in enumerate(P): d=PF.across(a,p); g=np.isfinite(d); q.append((round(float(np.median(d[g])),1) if g.any() else 99,round(float(g.mean()),2),i,len(p)))
    print(t,"[median px, share of the stroke beside, lash, length] best with >= 60 %:",sorted(x for x in q if x[1]>=.6)[:2],"| any:",sorted(x for x in q if x[1]>=.25)[:4])
    if t==sys.argv[1]: im=F0=PF.F[56291]; cv2.imwrite(OUT+"REVIEW/_arcA.png",cv2.polylines(cv2.cvtColor(cv2.resize(np.clip((im[200:560]-30)*1.4,0,255).astype(np.uint8),None,fx=2.4,fy=2.4),cv2.COLOR_GRAY2BGR),[np.round((a-[0,200])*2.4).astype(np.int32)],False,(255,255,0),1))
