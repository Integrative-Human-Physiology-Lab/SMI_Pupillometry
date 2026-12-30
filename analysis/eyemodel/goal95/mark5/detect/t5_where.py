# where must the trident's shadow fall in clip 5? prongs 18, 12(+22), 19(+21); height 2.3 mm at the line top (as K) rising to hb at the tip; lamps near / far / temporal
import json,sys,numpy as np,cv2;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import shadow_engine as SE
from outline_single import dark
SE.T_=np.array(SE.G["T"][4]);COL={"near":(80,220,255),"far":(255,200,60),"temporal":(120,255,120)}
def prongs(f):
    L={q["n"]:np.array(q["p"],float) for q in json.load(open(f"_test/t_{f}.json"))["old"] if q["v"]=="clip5"};s=lambda p:p[np.argsort(p[:,1])]
    a,b,c=s(L[18]),s(L[12]),s(L[19]);t=s(L[22]);b=np.vstack([b[b[:,1]<t[0,1]],t[t[:,1]>b[:,1].max()-12] if len(t) else t]);c=np.vstack([c,s(L[21])]);return {"18":a,"12":b,"19":c}
def th(p,lamp,h0,hb,up=-1.):l=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];return SE.cast(p,h0+(hb-h0)*l/l[-1],SE.LAMP[lamp]+[0,up,0])
if __name__=="__main__":
    T=[]
    for f in(42709,42721):
        P=prongs(f);print("frame",f-42699)
        for la in COL:
            for hb in(2.3,3,4,5,6):print("  %-8s tip height %.1f mm: shadow tips (crop px)"%(la,hb),{k:np.round(th(p,la,2.3,hb)[-1]-[900,0]).tolist() for k,p in P.items()})
        g=cv2.imread(f"f/{f}.png",0).astype(np.float32);_,d=dark(g);v=np.clip(150-d*700,0,255).astype(np.uint8);z=2;x0,y0,x1,y1=60,430,787,850;c=cv2.resize(cv2.cvtColor(v,8)[y0:y1,x0:x1],None,fx=z,fy=z,interpolation=1)
        for hbs in((None,),(3.,5.)):
            e=c.copy()
            for k,p in P.items():
                cv2.polylines(e,[np.round((p-[900+x0,y0])*z).astype(np.int32)],False,(255,120,255),2,16)
                for hb in hbs:
                    if hb:
                        for la in("near","far"):
                            q=th(p,la,2.3,hb);q=q[np.isfinite(q).all(1)];q=np.round((q-[900+x0,y0])*z).astype(np.int32);cv2.polylines(e,[q],False,COL[la],1 if hb==3 else 2,16)
            cv2.putText(e,"clip 5 frame %d, darkness map%s"%(f-42699,"" if hbs[0] is None else " | near yellow, far blue; thin 3 mm, thick 5 mm"),(8,24),0,.7,(0,0,0),4,16);cv2.putText(e,"clip 5 frame %d, darkness map%s"%(f-42699,"" if hbs[0] is None else " | near yellow, far blue; thin 3 mm, thick 5 mm"),(8,24),0,.7,(80,255,255),2,16);T.append(e)
    cv2.imwrite("nets/chk.png",np.vstack(T))
