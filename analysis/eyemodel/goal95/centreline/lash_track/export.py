from com import *
import pickle,base64
from seeds import even,snap
FU=pickle.load(open("fused.pkl","rb"));Z=np.load("hp.npz");H=[Z[str(c)].astype(np.float32) for c in range(5)]
g21=np.arange(21)*32.;gg=np.stack(np.meshgrid(g21,g21),-1).reshape(-1,2);S=json.load(open("seeds.json"));A=[];rows=[]
for c in range(5):
    for i in range(len(H[c])):
        for d in(1,-1):A.append(samp(FU[(c,i,d)],gg) if (c,i,d) in FU else np.zeros((441,2)))
q=np.round(np.array(A)*16).clip(-32767,32767).astype("<i2");json.dump({"data":base64.b64encode(q.tobytes()).decode()},open("../phone_trace/site/motion.json","w"));print("motion",q.shape,os.path.getsize("../phone_trace/site/motion.json"))
A=np.array(A).reshape(-1,21,21,2);base=np.cumsum([0]+[len(h) for h in H])
def hop(c,i,d,p):   # exactly what the page does
    m=(p/32).astype(np.float32);F=A[(base[c]+i)*2+(d<0)];return p+np.stack([cv2.remap(F[...,k].astype(np.float32),m[:,0][None],m[:,1][None],1,borderMode=cv2.BORDER_REPLICATE)[0] for k in(0,1)],1)
old=json.load(open("old_F.json"));col=[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]
def sheet(c,f0,LS,fs,name,z=2):
    o=np.array([X0,CL[c][2]]);R=[]
    M=[np.vstack([np.array(q["m"]).reshape(2,3),[0,0,1]]) for q in old if q["c"]==c];a0=f0-CL[c][0]
    for f in fs:
        j=f-CL[c][0];im=np.minimum(raw(c)[j],190);im=cv2.createCLAHE(2.5,(8,8)).apply(im);P=[]
        for l,p in LS.items():
            q=np.array(p)-o
            for i in range(a0,j,1 if j>a0 else -1):q=hop(c,i,1 if j>a0 else -1,q)
            P.append(q)
        y0=int(np.clip(np.mean([p.mean(0)[1] for p in P])-120,0,N-240));x0=int(np.clip(np.mean([p.mean(0)[0] for p in P])-190,0,N-380));a=cv2.cvtColor(cv2.resize(im[y0:y0+240,x0:x0+380],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
        for l,p,q in zip(LS,LS.values(),P):
            u=np.c_[np.array(p),np.ones(5)]@(M[j]@np.linalg.inv(M[a0])).T
            cv2.polylines(a,[((u[:,:2]-o-[x0,y0]+.5)*z).astype(int)],False,col[(int(l)-1)%5],2,16);cv2.polylines(b,[((even(q,20)-[x0,y0]+.5)*z).astype(int)],False,col[(int(l)-1)%5],2,16)
        cv2.putText(a,"%d old"%f,(6,24),0,.7,(255,255,255),2);cv2.putText(b,"%d new"%f,(6,24),0,.7,(255,255,255),2);R.append(np.hstack([a,b]))
    cv2.imwrite(name,np.vstack(R))
LS={k.split("|")[2]:v for k,v in S.items() if k.startswith("0|")};sheet(0,50009,LS,[49993,49999,50017,50021,50025,50029,50040,50049],"new0.png")
