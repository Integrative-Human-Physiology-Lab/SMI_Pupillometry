from c2clump import *
from c2move_core import flat
OLD=dict(top=2.4,bottom=6.0,bulge=-1.2,tilt=.4,up=-1,lamp="near")
def sc(f,c,G,ok,off=(0,0)):
    v=[]
    for s in shadow(f,c):
        s=s[np.isfinite(s).all(1)]
        if len(s)<3:continue
        s=rs(s,30)+off;x=s[:,0].round().astype(int);y=s[:,1].round().astype(int);m=(x>2)&(x<785)&(y>2)&(y<1077);x,y=x[m],y[m];w=ok[y,x];v+=(-100*G[y,x][w]).tolist()
    return np.mean(v) if len(v)>40 else np.nan,len(v)
el=lambda c:(lambda L:np.degrees(np.arctan2(L[1],np.hypot(L[0],L[2]))))(np.array(g["L"][c["lamp"]])+[0,c["up"],0]-T_)
print("elevation of the lamp: now %.0f deg, clip 5 setting %.0f deg"%(el(st),el(OLD)));A=[]
for f in range(42613,42627):
    G=flat(f,1.5,14);l=np.minimum(im(f),200).astype(float);z=np.load(D+f"detect/maps/{f}.npz")["clump"]>0;P=np.zeros((1080,960),np.uint8)
    for p,_ in clump(f):cv2.polylines(P,[p.astype(np.int32)],0,1,13)
    ok=(P==0)&(im(f)<190)&(cv2.dilate((im(f)>190).astype(np.uint8),np.ones((9,9)))==0);yy,xx=np.mgrid[0:1080,0:960]
    lid=np.interp(np.arange(960),*np.array(sorted([(p[:,0].min(),p[:,1].min()) for p,_ in clump(f)])).T);ok&=yy>lid[None]+8
    a,n=sc(f,st,G,ok);b=[sc(f,st,G,ok,(dx,dy))[0] for dx in range(-40,41,8) for dy in range(-24,41,8) if abs(dx)+abs(dy)>8];b=[q for q in b if q==q];o,_=sc(f,OLD,G,ok);A.append((np.mean(np.array(b)<a),a,np.mean(b),o));print(f-42608,"darkness on lines %.2f | moved copies %.2f, beats %.0f%% | clip 5 setting %.2f | points %d"%(a,np.mean(b),100*A[-1][0],o,n))
print("mean beats %.0f%%"%(100*np.mean([a[0] for a in A])))
