import rt2,rt,lash_strip as S,numpy as np,pickle
K=S.K;G={}
for c,t,d,V,log in pickle.load(open(K.OUT+"gpaths.pkl","rb")):G.setdefault(c,{}).update(V[0][1])
OUT={}
for nm,k in(("lid from Kalman alone",lambda c:dict(through=True)),("lid from the GPU search",lambda c:dict(through=True,X=G[c]))):
    print("\n"+nm);tot=[]
    for c,t in rt.LOW.items():
        TT,_,ms=rt2.run(c,hide=True,**k(c));F=rt.FF[c];h=[];q=[]
        fast=[f for i,f in enumerate(F) if i and abs(S.H[f]-S.H[F[i-1]])>rt2.FAST]
        for f in fast:
            P=[x.h[f] for x in TT if f in x.h and len([g for g in x.h if F.index(g)<F.index(f)])>=3]
            if len(P)>=5 and rt.hid[f].any():h.append((rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH])))
        for x in TT:                       # tracks alive before and after, lid at the same height
            fs=sorted(x.h,key=F.index);b=[(abs(S.H[a]-S.H[e]),a,e) for a in fs if F.index(a)<t-3 for e in fs if F.index(e)>t+3 and abs(S.H[a]-S.H[e])<12 and S.H[F[t]]-S.H[a]>60]
            if not b:continue
            _,a,e=min(b);A,B=K.touv(a,x.h[a]),K.touv(e,x.h[e]);sA=rt2.strip(a,x.h[a]);sB=rt2.strip(e,x.h[e]);o=[y for y in TT if y is not x and e in y.h];n=min(o,key=lambda y:np.hypot(*(y.h[e].mean(0)-x.h[e].mean(0)))) if o else None;q.append((np.hypot(*(A-B).T).mean(),(sA*sB).mean(),(sA*rt2.strip(e,n.h[e])).mean() if n else -1))
        q=np.array(q).reshape(-1,3);tot.append(q);print("  clip %d: fast frames %d, hidden lines covered there %s | tracks alive on both sides of the blink %d, moved from their place median %s px"%(c+1,len(fast),"%.2f (sideways %.2f)"%tuple(np.nanmean(h,0)) if h else "-",len(q),np.median(q[:,0]).round() if len(q) else "-"));OUT[nm,c]=rt2.run(c,hide=False,**k(c))[0]
    q=np.concatenate(tot);print("  ALL: %d tracks crossed; back within 10 px %.2f; picture strip says same lash rather than its neighbour %.2f"%(len(q),np.mean(q[:,0]<10),np.mean(q[:,1]>q[:,2])) if len(q) else "  none crossed")
pickle.dump({k:[dict(h=t.h,seen=t.seen) for t in v] for k,v in OUT.items()},open(K.OUT+"blinkrun.pkl","wb"));print("BLINKDONE")
