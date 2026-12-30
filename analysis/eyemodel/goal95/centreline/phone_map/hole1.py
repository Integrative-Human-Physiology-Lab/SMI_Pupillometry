import numpy as np,cv2,json
Z=np.load("full.npz");T=json.load(open("tracks.json"));V=Z["49993"]
H=np.array([[1404.3,646.3],[1430.8,695.1],[1466.7,719.1],[1453.9,679.5],[1429,642.6],[1390.3,633.5]]);P=np.array([[1259.7,647.8],[1223.1,683.7],[1218.1,720.9],[1250.1,704],[1264.2,684.3],[1265.1,641]])
def show(f,pol,x0,y0,w=420,h=300,s=3):
    im=V[f-49993].astype(np.float32);g=np.clip((np.minimum(im[y0:y0+h,x0:x0+w],170)-20)/150*255,0,255).astype(np.uint8);g=cv2.createCLAHE(4.,(4,4)).apply(g);a=cv2.cvtColor(cv2.resize(g,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy();q=lambda p:[((np.array(p)-[x0,y0]+.5)*s).astype(int)]
    for p,c in pol:cv2.polylines(b,q(p),True,c,2,16)
    k=next((k for k,(u,v) in dict(b=(49996,50017),b2=(50036,50049)).items() if u<=f<=v))
    for l,c in zip(["K1","K2","K3","N4","N5"],[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]):cv2.polylines(b,q(T[k][str(f)][l]),False,c,1,16)
    cv2.putText(b,str(f),(8,28),0,.9,(255,255,255),2);return np.hstack([a,b])
cv2.imwrite("hole1.png",np.vstack([show(50017,[(H,(255,255,255))],1160,560),show(50045,[(P,(255,255,255))],1160,520)]))
A=np.c_[H,np.ones(6)];M,res,_,_=np.linalg.lstsq(A,P,rcond=None);e=np.linalg.norm(A@M-P,axis=1);print("affine",M.T.round(2).tolist(),"rms px",np.sqrt((e**2).mean()).round(1),"det",np.linalg.det(M[:2]).round(2))
best=[]
for r in range(6):
    for flip in(0,1):
        Q=P[::-1] if flip else P;Q=np.roll(Q,r,0);m=np.linalg.lstsq(A,Q,rcond=None)[0];best.append((np.sqrt(((A@m-Q)**2).sum(1).mean()).round(1),r,flip))
print(sorted(best))
for k,f in(("b",49997),("b",50009),("b",50016),("b",50017),("b2",50037),("b2",50041),("b2",50045)):print(f,{l:np.round(T[k][str(f)][l][-1]).tolist() for l in T[k][str(f)]})
