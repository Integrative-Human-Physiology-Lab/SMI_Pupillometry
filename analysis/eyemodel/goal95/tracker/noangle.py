"""Tracker without the angle rule of the line finder (Valentin 2026-12-30: "get rid of it for a moment"). Lines: idcard/cards_noangle.pkl (CARD_ANGLE=0 CARDS=cards_noangle.pkl run.py idcard/cards.py); it holds every old line plus the ones running along the lid. Score: the SAME old lines hidden in both runs.
CARDS=<file> run.py tracker/noangle.py  -> writes noangle_<file>; then run.py tracker/noangle.py page"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import core as C,rt,rt3,lash_strip as S,numpy as np,pickle,json
from concurrent.futures import ProcessPoolExecutor
D0=os.environ["LASH_DATA"];NAME=os.environ.get("CARDS","cards.pkl");key=lambda k:tuple(np.round(k["pts"],2).ravel())
if NAME!="cards.pkl":    # hidden lines = exactly those of the normal run; the extra lines are never hidden and never scored
    C0=pickle.load(open(D0+"/idcard/cards.pkl","rb"));OLD={}
    for f in S.C:h={key(k):bool(v) for k,v in zip(C0[f],rt.hid[f] if len(rt.hid[f])==len(C0[f]) else np.random.default_rng(f).random(len(C0[f]))<.3)};h0=np.random.default_rng(f).random(len(C0[f]))<.3;h={key(k):bool(v) for k,v in zip(C0[f],h0)};rt.hid[f]=np.array([h.get(key(k),False) for k in S.C[f]],bool);OLD[f]=[key(k) in h for k in S.C[f]]
else:OLD={f:[True]*len(S.C[f]) for f in S.C}
def one(a):
    c,b=a;F=rt.FF[c];dr={f:{i for i,h in enumerate(rt.hid[f]) if h} for f in F};T=C.run(c,dr,bend=b);TT=C.run(c,bend=b);h0=np.median([S.H[f] for f in F[2:14]]);o=[]
    for i,f in enumerate(F):
        if i<4 or not rt.hid[f].any():continue
        P=[t.h[f] for t in T if f in t.h and sum(g!=f for g in t.seen)>=3]
        if len(P)<5:continue
        k=0 if i>rt.LOW[c]+4 and abs(S.H[f]-S.H[F[i-1]])<=C.FAST else 1 if S.H[f]-h0>60 else 2 if i<rt.LOW[c] else 3;o.append((k,rt.hidden(f,P),np.mean([rt.hidden(f,P,s) for s in rt.SH]),len(P)))
    return c,b,np.array(o,float),[dict(id=t.id,h=t.h,seen=t.seen,old=np.mean([OLD[f][q] for f,q in t.seen.items()])) for t in TT]
if __name__=="__main__" and sys.argv[1:]!=["page"]:
    with ProcessPoolExecutor(8) as ex:pickle.dump(list(ex.map(one,[(c,b) for b in(None,"root") for c in sorted(rt.FF)])),open(D0+"/tracker/noangle_"+NAME,"wb"));print("done",NAME,sum(h.sum() for h in rt.hid.values()),"hidden")
elif __name__=="__main__":
    from compare_saved import near_pairs,O,NL
    import re
    A,B=[{(r[0],r[1]):r for r in pickle.load(open(D0+"/tracker/noangle_"+n,"rb"))} for n in("cards.pkl","cards_noangle.pkl")];cs=sorted(rt.FF)
    for b in(None,"root"):
        print("lid",b or "straight")
        for k,n in((2,"before the blink"),(1,"in the blink"),(0,"after it")):
            m=[np.nanmean(np.concatenate([R[c,b][2] for c in cs])[lambda a:a[:,0]==k] if 0 else (lambda a:a[a[:,0]==k,1:])(np.concatenate([R[c,b][2] for c in cs])),0) for R in(A,B)];d=np.array([(lambda x,y:np.nanmean(y[y[:,0]==k,1])-np.nanmean(x[x[:,0]==k,1]) if (x[:,0]==k).any() and (y[:,0]==k).any() else np.nan)(A[c,b][2],B[c,b][2]) for c in cs]);d=d[np.isfinite(d)];print("  %-17s with rule %.3f (chance %.3f) | without %.3f (chance %.3f) | clips better %d worse %d"%(n,*m[0][:2],*m[1][:2],(d>0).sum(),(d<0).sum()))
        T=[t for c in cs for t in B[c,b][3]];print("  lashes: with rule %d, without %d, of these mostly on the extra lines: %d"%(sum(len(A[c,b][3]) for c in cs),len(T),sum(t["old"]<.5 for t in T)))
    D=json.load(open(O));N="NO angle rule, curved lid";r1=lambda q:[[round(float(x)+.5,1),round(float(y)+.5,1)] for x,y in q];V={};L={}
    for c in cs:
        k=str(c);F=rt.FF[c];W=D["versions"][NL][k];n=len(W[str(F[0])]);X=[dict(h={f:np.array(W[str(f)][i],float)-.5 for f in F if W[str(f)][i]}) for i in range(n)];X=[x if x["h"] else None for x in X];T=[t for t in B[c,"root"][3] if len(t["seen"])>=8];m=near_pairs(X,T,F);u=set(m.values());Z=[T[m[i]] if i in m else None for i in range(n)]+[t for j,t in enumerate(T) if j not in u];V[k]={str(f):[r1(t["h"][f]) if t and f in t["h"] else None for t in Z] for f in F};L[k]={str(f):[int(bool(t) and f in t["seen"]) for t in Z] for f in F};print("clip",c+1,len(T),"lashes,",len(m),"same as with the rule; new numbers start at",n+1)
    D["versions"][N]=V;D["live"][N]=L;json.dump(D,open(O+".tmp","w"));os.replace(O+".tmp",O);p=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/centreline/REVIEW/page_compare.html";h=open(p,encoding="utf8").read();open(p,"w",encoding="utf8").write(re.sub(r'ver="[^"]*";ver2="[^"]*";',lambda m:'ver="%s";ver2="%s";'%(N,NL),h))
