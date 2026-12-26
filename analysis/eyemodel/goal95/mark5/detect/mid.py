from caster import *
print("middle lashes: best any lamp, wide lamp range")
for n in BD:
    for l in("Lash 1","Lash 2","Lash 3","Lash 4","my 13"):
        P=Cn[l];best=(99.,"near",0,0,0)
        for lamp in("near","far","temporal"):
            for h0 in(0,.25,.5,1,2,3,4):
                for h1 in(0,.25,.5,1,1.5,2,3,4,6):
                    for u in range(-20,41,5):
                        e=np.mean([err(BD[n][f],cast(P[f],h0,h1,u,lamp)) for f in(42713,42717,42721)])
                        if e<best[0]:best=(e,lamp,h0,h1,u)
        t=np.mean([err(BD[n][f],cast(P[f],*best[2:],best[1])) for f in TEST]);print(" ",n,l,best,"fast %.1f"%t)
f=42716;C=dict(zip(S,[(94,224,94),(255,170,40),(80,220,255),(255,120,255)]));R=[]
a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);z=2.6
for lamp in("near","far"):
    b=cv2.resize(a[430:760,60:560],None,fx=z,fy=z,interpolation=2);q=lambda p:((np.asarray(p)-[60,430]+.5)*z).astype(np.int32)
    for n in BD:cv2.polylines(b,[q(BD[n][f])],0,(200,140,255),5,16)
    for l in S:
        cv2.polylines(b,[q(Cn[l][f])],0,C[l],2,16)
        for h in(.5,1,2):
            c=cast(Cn[l][f],h*.5,h,10,lamp)
            if not np.isnan(c).any():cv2.polylines(b,[q(c)],0,tuple(int(v*(.45+.18*h)) for v in C[l]),1,16);cv2.putText(b,"%s@%.1f"%(l[5:],h),tuple(int(v) for v in q(c)[-1]),0,.5,C[l],1,16)
    cv2.putText(b,lamp,(8,28),0,1,(255,255,255),2);R.append(b)
cv2.imwrite("nets/chk.png",np.vstack(R))
