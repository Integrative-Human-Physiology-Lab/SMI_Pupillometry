# are the strands before the blink (mt4a) the same as after it (mt4)? traced separately. one affine map between the stretches (fitted on the strands, ICP), then: share of strand length that lies on ONE strand of the other stretch.
# control: same fit started from sideways shifts of 40-110 px (wrong pairing gets its own best fit too)
import pickle,numpy as np,cv2
from scipy.spatial import cKDTree
R=pickle.load(open("detect/strands_video.pkl","rb"));A=[c for c,u in R["mt4a"]["S"] if len(c)>=14];B=[c for c,u in R["mt4"]["S"] if len(c)>=14];la,lb=R["mt4a"]["G"]["lid"],R["mt4"]["G"]["lid"];dy=np.median((lb-la)[250:740])
P=np.concatenate(A);Q=np.concatenate(B);tan=lambda S:np.concatenate([np.gradient(c,axis=0)/np.maximum(np.hypot(*np.gradient(c,axis=0).T),1e-6)[:,None] for c in S]);tp,tq=tan(A),tan(B);T=cKDTree(Q);m=P.mean(0)
def fit(dx):
    M=np.array([[1,0],[0,1],[m[0]+dx,m[1]+dy]],float);H=np.c_[P-m,np.ones(len(P))]
    for tol in np.r_[np.linspace(22,6,14),[5]*6]:
        X=H@M;d,j=T.query(X);k=(d<tol)&(np.abs((tp*tq[j]).sum(1))>.9)
        if k.sum()<30:break
        n=np.c_[-tq[j][k,1],tq[j][k,0]];h=H[k];J=np.c_[h[:,:1]*n[:,:1],h[:,1:2]*n[:,:1],n[:,:1],h[:,:1]*n[:,1:],h[:,1:2]*n[:,1:],n[:,1:]];r=((Q[j][k]-X[k])*n).sum(1);L=np.diag([2e5,2e5,1,2e5,2e5,1]);b0=np.array([M[0,0]-1,M[1,0],0,M[0,1],M[1,1]-1,0]);D=np.linalg.solve(J.T@J+L,J.T@r-L@b0*np.array([1,1,0,1,1,0]));M=M+np.array([[D[0],D[3]],[D[1],D[4]],[D[2],D[5]]])
    return M
def score(M,tol=5.):
    s=[];pair=[]
    for i,c in enumerate(A):q=np.c_[c-m,np.ones(len(c))]@M;f=[(cKDTree(b).query(q)[0]<tol).mean() for b in B];s.append(max(f));pair.append(int(np.argmax(f)))
    b=[max((cKDTree(np.c_[c-m,np.ones(len(c))]@M).query(q)[0]<tol).mean() for c in A) for q in B];return np.array(s),np.array(b),pair
w=np.array([len(c) for c in A]);wb=np.array([len(c) for c in B]);f=lambda s,b:(np.average(s,weights=w)+np.average(b,weights=wb))/2
M=max((fit(d) for d in(-20,-10,0,10,20)),key=lambda M:f(*score(M)[:2]));s,b,p=score(M);print("strands >=28 px: before",len(A),"after",len(B));print("same place: length on one strand of the other stretch: before %.2f after %.2f mean %.2f"%(np.average(s,weights=w),np.average(b,weights=wb),f(s,b)),"| >=70 %% repeated: %d of %d, %d of %d"%((s>=.7).sum(),len(s),(b>=.7).sum(),len(b)));print("map",np.round(M,2).tolist())
W=[f(*score(fit(d))[:2]) for d in(-110,-95,-80,-65,-50,-40,40,50,65,80,95,110)];print("wrong shifts:",np.round(W,2).tolist(),"best %.2f"%max(W));[print(i,"length",2*len(A[i]),"repeats %.2f"%s[i],"on",p[i],"root x %d"%A[i][0,0]) for i in range(len(A))]
I=cv2.imread(f"f/{R['mt4']['G']['F'][R['mt4']['G']['t0']]}.png",0);import motion_paths as MP;im=MP.cl.apply(I);y0=int(lb[250:740].min())-50;y1=int(lb[250:740].max())+190;Z=3;g=cv2.cvtColor(cv2.resize(im[y0:y1,235:750],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);h=lambda c:((c-[235,y0])*Z).astype(np.int32)
for c in B:cv2.polylines(g,[h(c)],False,(255,200,0),4,cv2.LINE_AA)
for c in A:cv2.polylines(g,[h(np.c_[c-m,np.ones(len(c))]@M)],False,(0,90,255),2,cv2.LINE_AA)
cv2.imwrite("nets/strands_repeat.png",g)
