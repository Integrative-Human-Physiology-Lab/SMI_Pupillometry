"""Picture check of lid_pose3d: the strip measured on the shut lid, moved as one solid piece, drawn on the photos; camera 28 was used, 26 and 59 were NOT. python -I tracker/lid_pose3d_look.py <MULTIFACE_blink folder> <out.png>"""
import sys,os;out=sys.argv[2];sys.argv[2]=os.path.dirname(out) or ".";sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid_pose3d import *
z=np.load(M+"/photos_5372021/lid_pose3d.npz");X,Z,cen,AX=z["X"],z["Z"],z["cen"],z["AX"];rw={int(r[0]):r for r in z["rows"]};A=X[Z==0]
for c in("400026","400059"):PM[c]=C[c][0]@C[c][1]
V0=mesh(REF);e,ea=V0[UPB].mean(0),V0[UPA].mean(0);q=(V0-(e+ea)/2)@AX.T;hd=(np.linalg.norm(V0-e,axis=1)>28)&(np.linalg.norm(V0-ea,axis=1)>28)&(q[:,1]>-45)&(q[:,1]<60)&(np.abs(q[:,0])<65)&(q[:,2]>-50)
low=np.array([A[np.abs(pj(c0,A)[:,0]-x)<4][np.argmax(pj(c0,A)[np.abs(pj(c0,A)[:,0]-x)<4][:,1])] for x in np.linspace(EDGE[0,0]+8,EDGE[-1,0]-8,14)])
R=[]
for c in(c0,"400026","400059"):
    T=[]
    for f in(31,32,33,34,36,40,57):
        if f==REF:Ro_,d=np.eye(3),np.zeros(3)
        else:Ro_=AX.T@Ro.from_rotvec(rw[f][1:4],degrees=True).as_matrix()@AX;d=AX.T@rw[f][4:7]
        Rh,th=kabsch(mesh(f)[hd],V0[hd]);mv=lambda P:((((P-cen)@Ro_.T+cen+d)-th)@Rh)
        n=os.path.basename(O[f-1])[:-4];a=cv2.imread(glob.glob(M+f"/photos_5372021/**/{c}/{n}.png",recursive=True)[0]);x,y=pj(c,V0[UPB].mean(0)[None])[0].astype(int);x,y=x-95,y-125;s=3
        b=cv2.convertScaleAbs(cv2.resize(a[y:y+200,x:x+190],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),alpha=1.6,beta=8);p=(pj(c,mv(A))-[x,y]+.5)*s;l=(pj(c,mv(low))-[x,y]+.5)*s
        for v in p[::3]:cv2.circle(b,tuple(int(t) for t in v),2,(255,220,0),-1)
        cv2.polylines(b,[np.int32(l)],False,(0,140,255),2,cv2.LINE_AA);cv2.putText(b,"cam %s%s frame %d"%(c[-2:],"" if c==c0 else " (not used)",f),(6,24),0,.7,(0,255,255),2);T.append(cv2.resize(b,None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA))
    R.append(np.hstack(T))
cv2.imwrite(out,np.vstack(R));print(np.vstack(R).shape)
