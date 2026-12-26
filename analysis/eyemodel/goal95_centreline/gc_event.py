"""amendment_2: per event the frame best tied to 42957 and the one best tied to 42960 / 42966, joined by small steps -> events.pkl (routes in the format of routes.pkl)"""
from gc_routes import *
EV=[int(x) for x in sys.argv[1].split(",")] if len(sys.argv)>1 else []
RG2=(-90,90,-95,95)
def tie(a):
    f,g=a
    try: b,v=match(H_(f),H_(g),BD[f],RG2,6); return a,(b[0],v[0] if v else 0.)
    except Exception: return a,(0,0)
def rt_(e):
    ev,l,h,top=e; st=[l]; 
    while st[-1]!=h: st.append(st[-1]+int(np.clip(h-st[-1],-3,3)))
    seq=[42957]+st+([top,42961,42962,42963,42964,42966] if top==42960 else [42966]); pol=BD[42957]; out=[]
    try:
        for a,b in zip(seq[:-1],seq[1:]):
            x=hop(a,b,pol,RG2); cross=abs(a-b)>100; good=(x["score"]>=.55 and x["score"]-x["rival"]>=.2 and x["tb"]<=2) if cross else (x["score"]>=.6 and x["tb"]<=2); out.append(x); pol=x["pol"]
            if not good: return e,out,f"{a}->{b} {x['score']:.2f}/{x['rival']:.2f} back {x['tb']:.1f}"
    except Exception as q: return e,out,"no match"
    return e,out,None
if __name__=="__main__":
    fr=[g for e in EV for g in range(e-18,e+19,2) if g in SL and g//9000%2==0]; 
    with Pool(3) as p:
        T=dict(p.imap_unordered(tie,[(f,g) for g in fr for f in (42957,42960,42966)],chunksize=6)); pickle.dump(T,open(OUT+"event_ties.pkl","wb")); J_=[]
        for e in EV:
            G=[g for g in range(e-18,e+19,2) if (42957,g) in T]; q=lambda f,g:T[f,g][0] if T[f,g][0]-T[f,g][1]>=.2 else 0
            lo=sorted(G,key=lambda g:-q(42957,g))[:2]; hi=sorted([(q(f,g),g,f) for g in G for f in (42960,42966)],reverse=True)[:2]; print(e,"best low",[(g,round(q(42957,g),2)) for g in lo],"best high",[(g,f,round(s,2)) for s,g,f in hi],flush=True)
            if q(42957,lo[0])>=.55 and hi[0][0]>=.55: J_+=[(e,l,h[1],h[2]) for l in lo for h in hi if q(42957,l)>=.55 and h[0]>=.55]
        print("chains to try",len(J_),flush=True); best={}
        for e,out,why in p.imap_unordered(rt_,J_):
            print("  ",e,"OK" if why is None else "fails at "+why,flush=True)
            if why is None and (e[0] not in best or len(out)<len(best[e[0]])): best[e[0]]=out
    pickle.dump(best,open(OUT+"events.pkl","wb")); print("usable events",list(best))
