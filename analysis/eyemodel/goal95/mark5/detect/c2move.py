# do the three lines ride the eye (vessels) or the lid/lashes (shadow)? find the 3-line pattern in every frame by its own picture; compare with the eye (glint-free limbus/sclera texture patch) and the lashes
from have import *
I2={h:i for i,(c,h) in enumerate(V.L)}
def flat(f,s=2,b=18):
    a=np.minimum(im(f),200);l=np.log(cv2.medianBlur(a,5).astype(np.float32)+10);return cv2.GaussianBlur(l,(0,0),s)-cv2.GaussianBlur(l,(0,0),b)
FR=range(42609,42651)
def loc(T,f,c,r=60):
    x0,y0,x1,y1=c;F=flat(f);a,b=max(x0-r,0),max(y0-r,0);R=cv2.matchTemplate(F[b:y1+r,a:x1+r],T,cv2.TM_CCOEFF_NORMED);_,m,_,p=cv2.minMaxLoc(R);return p[0]+a-x0,p[1]+b-y0,m
bx=dict(lines=(425,515,590,650),limbus=(120,480,240,760))
T={k:np.mean([flat(f) for f in(42622,42623,42624)],0)[b[1]:b[3],b[0]:b[2]] for k,b in bx.items()}
for f in FR:
    o=[loc(T[k],f,bx[k]) for k in bx];p=np.array([[480,440],[540,480],[420,420]],np.float32)
    try:
        u,v=V.field(2*I2[42623]+1,p[:,:1]+900,p[:,1:]);u,v=V.field(2*I2[f],u,v);l=(np.c_[u-900,v]-p).mean(0).round(1).tolist()
    except Exception as e:l=None
    d=np.minimum(im(f),200)[300:760,0:300].astype(np.float32);print(f,f-42608,"lines dx %3d dy %3d (%.2f)"%o[0],"| limbus dx %3d dy %3d (%.2f)"%o[1],"| lashes",l,"| pupil area",int((im(f)[250:900,0:300]<45).sum()))
