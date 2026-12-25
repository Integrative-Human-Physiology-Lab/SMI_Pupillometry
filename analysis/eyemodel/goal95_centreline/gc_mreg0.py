"""coarse registration of every multi-pose stack to T: masked template NCC of the high-passed lash band per third (dx +-60, dy -160..+260 px). phi of the closure job is NOT used (it mislabels wide-open frames)."""
from gc_common import *
z=np.load(OUT+"mstack.npz"); S=z["S"]; m=json.loads(str(z["meta"])); T=np.load(OUT+"stack_T.npz")["mean"]; hp=lambda a:(lambda l:l-cv2.GaussianBlur(l,(0,0),12))(cv2.GaussianBlur(np.log(np.clip(a,8,None)),(0,0),2.)).astype(np.float32)
b=DA.border531(); yy=np.arange(600)[:,None]; band=((yy>b[None]-190)&(yy<b[None]+10)); Th=hp(T); X=[(0,420),(420,800),(800,1130),(1050,1400)]; out=[]
for i,a in enumerate(S):
    A=np.pad(hp(a)[:,:],((250,200),(80,80))); r=[]
    for x0,x1 in X:
        ys=np.where(band[:,x0:x1].any(1))[0]; y0,y1=max(0,ys[0]),ys[-1]; tp=Th[y0:y1,x0:x1]; mk=band[y0:y1,x0:x1].astype(np.float32); R=cv2.matchTemplate(A[250+y0-200:250+y1+200,80+x0-70:80+x1+70],tp,cv2.TM_CCORR_NORMED,mask=mk); R=np.nan_to_num(R,posinf=0,neginf=0); _,v,_,p=cv2.minMaxLoc(R); r.append((round(float(v),2),p[0]-70,p[1]-200))
    out.append(r); print(m[i]["g0"],"H" if m[i]["held"] else "t",round(m[i]["phi"],1),r,flush=True)
json.dump(out,open(OUT+"mreg0.json","w"))
