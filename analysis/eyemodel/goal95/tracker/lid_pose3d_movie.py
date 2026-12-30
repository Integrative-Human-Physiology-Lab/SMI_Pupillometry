"""Blink movie with an arrow for the pose of the lash strip (lid_pose3d). Arrow = the way the middle of the strip faces, 9 mm long, true scale; ghost arrow = shut lid. Real photos; only the OPENING was measured, the closing half is the same frames backwards. Pose from frame 36 on = running median of 5.
python -I tracker/lid_pose3d_movie.py <MULTIFACE_blink folder> <picture folder>"""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lid_pose3d import *
z=np.load(M+"/photos_5372021/lid_pose3d.npz");X,Z,cen,AX=z["X"],z["Z"],z["cen"],z["AX"];W=z["rows"].copy();A=X[Z==0]
for k in range(len(W)):
    if W[k,0]>=36:W[k,1:7]=np.median(z["rows"][max(4,k-2):k+3,1:7],0)
rw={int(r[0]):r for r in W};VC=["400059","400028","400064"];NAME={"400059":"SIDE","400028":"FROM THE TEMPLE","400064":"FRONT"}
for c in VC:PM[c]=C[c][0]@C[c][1]
u=pj(c0,A)[:,0];mid=A[np.abs(u-(EDGE[4,0]))<14];m0=mid.mean(0);n0=np.linalg.svd(mid-m0)[2][2];n0*=np.sign((AX@n0)[2])
V0=mesh(REF);e,ea=V0[UPB].mean(0),V0[UPA].mean(0);q=(V0-(e+ea)/2)@AX.T;hd=(np.linalg.norm(V0-e,axis=1)>28)&(np.linalg.norm(V0-ea,axis=1)>28)&(q[:,1]>-45)&(q[:,1]<60)&(np.abs(q[:,0])<65)&(q[:,2]>-50)
el=lambda n:np.degrees(np.arcsin((AX@n)[1]));print("shut: strip faces %.0f deg up"%el(n0),len(mid))
def frame(f,tag):
    if f==REF:Rr,d=np.eye(3),np.zeros(3)
    else:Rr=AX.T@Ro.from_rotvec(rw[f][1:4],degrees=True).as_matrix()@AX;d=AX.T@rw[f][4:7]
    Rh,th=kabsch(mesh(f)[hd],V0[hd]);H=lambda P:(P-th)@Rh;mv=lambda P:H((P-cen)@Rr.T+cen+d);T=[];s=4;n=os.path.basename(O[f-1])[:-4]
    for c in VC:
        a=cv2.imread(glob.glob(M+f"/photos_5372021/**/{c}/{n}.png",recursive=True)[0]);x,y=pj(c,V0[UPB].mean(0)[None])[0].astype(int);x,y=x-(75 if c=="400059" else 95),y-168;b=cv2.convertScaleAbs(cv2.resize(a[y:y+215,x:x+160],None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),alpha=1.6,beta=8);px=lambda P:(pj(c,np.atleast_2d(P))-[x,y]+.5)*s;I=lambda v:tuple(int(t) for t in v)
        for v in px(mv(A))[::2]:cv2.circle(b,I(v),2,(255,220,0),-1,cv2.LINE_AA)
        m,g,h=px(np.array([mv(m0[None])[0],mv((m0+9*n0)[None])[0],mv(m0[None])[0]+9*Rh.T@n0]));cv2.arrowedLine(b,I(m),I(h),(200,200,200),2,cv2.LINE_AA,tipLength=.12);cv2.arrowedLine(b,I(m),I(g),(0,0,0),9,cv2.LINE_AA,tipLength=.2);cv2.arrowedLine(b,I(m),I(g),(0,90,255),5,cv2.LINE_AA,tipLength=.2);cv2.putText(b,NAME[c],(10,30),0,.8,(0,255,255),2,cv2.LINE_AA);T.append(b)
    F=np.hstack(T);bar=np.zeros((60,F.shape[1],3),np.uint8);up=(AX@d)[1];cv2.putText(bar,"%s   strip has risen %4.1f mm and turned up %2.0f deg from shut"%(tag,up,el(Rr@n0)-el(n0)),(12,40),0,.95,(255,255,255),2,cv2.LINE_AA);return np.vstack([F,bar])
sq=[31,32,33,34,35,36,37,38,40,44,48,52,57];OP=[frame(f,"OPENING") for f in sq];CL=[frame(f,"CLOSING (opening played backwards)") for f in sq];cv2.imwrite(OUT+"/movie_check.png",cv2.resize(np.vstack([OP[i] for i in(0,1,2,5,12)]),None,fx=.45,fy=.45,interpolation=cv2.INTER_AREA))
w=cv2.VideoWriter(M+"/photos_5372021/lid_pose_blink.mp4",cv2.VideoWriter_fourcc(*"avc1"),12,(OP[0].shape[1],OP[0].shape[0]))
for L,k in((CL[::-1],1),(OP,1)):
    for j,a in enumerate(L):
        for _ in range(10 if j in(0,len(L)-1) else 4):w.write(a)
w.release();open(M+"/photos_5372021/lid_pose_blink.html","w").write('<!doctype html><title>Lid pose in a blink</title><body style="margin:0;background:#111;color:#ddd;font:16px sans-serif"><video src="lid_pose_blink.mp4" autoplay loop muted controls style="width:100%;max-height:92vh"></video><p style="margin:6px 12px">Orange arrow: the way the lash strip faces now. Gray arrow: the way it faced when shut. Slowed down.')
print("ok",OP[0].shape,os.path.getsize(M+"/photos_5372021/lid_pose_blink.mp4"))
