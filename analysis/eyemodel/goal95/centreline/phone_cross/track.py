import json,cv2,numpy as np
V=np.load("vid/clip.npy",mmap_mode="r");A=48095;Z=np.load("../stack_T.npz");I=np.nan_to_num(Z["mean"]).astype(np.float32)
S=json.load(open("../crossings_T.json"))["sites"]
# coarse lid track: whole lash strip pieces, half-res
hp=lambda a:cv2.GaussianBlur(a,(0,0),1.5)-cv2.GaussianBlur(a,(0,0),12)
T=[]
C=[(200,250),(420,200),(640,180),(860,220),(1080,290),(1250,400)]
con=np.load("../contact.npy");print("contact",con.shape,con[:2] if con.ndim>1 else con[::200])
for cx in range(150,1300,190):
    cy=int(np.median([s["centre_px"][1] for s in sorted(S,key=lambda s:abs(s["centre_px"][0]-cx))[:4]]));T.append((cx,cy))
R=np.zeros((len(V),len(T),3),np.float32)
for n in range(len(V)):
    F=hp(V[n].astype(np.float32))
    for j,(cx,cy) in enumerate(T):
        t=hp(I)[max(0,cy-50):cy+50,cx-90:cx+90];y0=max(0,cy-50);ys=max(0,y0-130);xs=max(0,cx-90+235-50);w=F[ys:y0+t.shape[0]+130,xs:cx+90+235+50]
        r=cv2.matchTemplate(w,t,cv2.TM_CCOEFF_NORMED);_,m,_,p=cv2.minMaxLoc(r);R[n,j]=[p[0]+xs-(cx-90+235),p[1]+ys-y0,m]
np.save("vid/track.npy",R)
print(T);dy=np.median(np.where(R[:,:,2]>.45,R[:,:,1],np.nan),1);d=np.nanmedian(np.where(R[:,:,2]>.4,R[:,:,1],np.nan),1)
for k in range(0,len(d),20):print(A+k,np.round(d[k],0),np.round(np.median(R[k,:,2]),2),end=" | ")
