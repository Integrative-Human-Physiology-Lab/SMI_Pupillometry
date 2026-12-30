import rt,rt2,rt3,lash_strip as S,numpy as np
K=S.K;FF=rt.FF
def pic(c,TT):
    F=FF[c];t0=rt.LOW[c];v=[]
    for x in TT:
        b=[(abs(S.H[a]-S.H[e]),-F.index(e),a,e) for a in x.seen if F.index(a)<t0-3 for e in x.seen if F.index(e)>t0+3 and abs(S.H[a]-S.H[e])<15]
        if not b:continue
        _,_,a,e=min(b);o=[y for y in TT if y is not x and a in y.h]
        if not o:continue
        y=min(o,key=lambda y:np.hypot(*(y.h[a].mean(0)-x.h[a].mean(0))));s=rt2.strip(e,x.h[e]);v.append(((s*rt2.strip(a,x.h[a])).mean(),(s*rt2.strip(a,y.h[a])).mean()))
    return v
for nm,kw in(("without same-spot",dict(home=False)),("same spot",{}),("control: spot pushed +12 px",dict(push=12.)),("control: spot pushed -12 px",dict(push=-12.))):
    V=[];n=0;lg=[]
    for c in rt.LOW:
        TT,_=rt3.run(c,log=lg,**kw);v=pic(c,TT);V+=v;n+=len(TT)
        if c==0 and nm in("without same-spot","same spot"):
            F=FF[0];x=next(t for t in TT if t.seen.get(F[22])==28);w=[F.index(f)+1 for f in sorted(x.seen)];print("   lash 10 seen in frames",w,"; on its real line in frames 44/50/57:",[x.seen.get(F[g-1]) for g in(44,50,57)],"(old spot = 22 / - / 24)")
    V=np.array(V).reshape(-1,2);print("%-30s numbers %d | seen on both sides of the blink %d, picture says itself not neighbour %.2f (agreement %.2f against %.2f)"%(nm,n,len(V),(V[:,0]>V[:,1]).mean(),*V.mean(0)),"| spots with a line: %d of %d"%(sum(l[1] for l in lg if True),max([0]+[sum(l[2] for l in lg)])),{c+1:sum(l[1] for l in lg if l[0]==c) for c in rt.LOW})
