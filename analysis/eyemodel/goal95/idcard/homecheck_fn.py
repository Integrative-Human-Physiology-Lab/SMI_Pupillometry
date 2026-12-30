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
