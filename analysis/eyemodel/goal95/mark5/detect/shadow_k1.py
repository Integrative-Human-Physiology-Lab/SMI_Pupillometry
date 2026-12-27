# What makes Valentin's own K shadow (K 1) fit? Undo one choice at a time; score = correlation of the shadow pattern (strands and holes) with the picture on the white below the lashes, against the same pattern shifted.
import json,numpy as np,cv2
R=json.load(open("detect/k1_ablate.json"));P=json.load(open("detect/pairs_before.json"));X0,X1,Y0,Y1=262,452,512,692;H={}
for f in R:
    g=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.5);bad=np.zeros(g.shape,np.uint8)
    for q in P[0]["f"][f].values():cv2.polylines(bad,[(np.array(q)-[900,0]).astype(np.int32)],False,1,17)
    k=(np.array(P[0]["f"][f]["K"])-[900,0]);bad|=cv2.dilate((g>150).astype(np.uint8),np.ones((9,9)));ok=(bad==0)[Y0:Y1,X0:X1];w=(bad==0).astype(np.float32);lo=cv2.GaussianBlur(g*w,(0,0),16)/(cv2.GaussianBlur(w,(0,0),16)+1e-6);H[f]=((1-g/np.maximum(lo,1))[Y0:Y1,X0:X1],ok)
def pat(L,w=6):
    m=np.zeros((1080,960),np.uint8)
    for q in L:
        q=np.array([z for z in q if z],float)
        if len(q)>2:cv2.polylines(m,[np.round((q-[900,0])*16).astype(np.int32)],False,255,w,cv2.LINE_AA,4)
    return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),2)
def cor(f,m,dx=0,dy=0):h,o=H[f];M=np.roll(m,(dy,dx),(0,1))[Y0:Y1,X0:X1];return np.corrcoef(M[o],h[o])[0,1] if M[o].std()>1e-3 else 0
S=np.arange(-32,33,4);out={}
print("strands lying on 66/67:",R["42615"]["near"],"of",R["42615"]["all"])
for v in R["42615"]["o"]:
    C=[]
    for f in R:m=pat(R[f]["o"][v]);C.append([[cor(f,m,dx,dy) for dx in S] for dy in S])
    C=np.mean(C,0);i=np.unravel_index(C.argmax(),C.shape);far=C[(np.abs(S)[:,None]>9)|(np.abs(S)[None]>9)];out[v]=C[8,8];print(f"{v:32s} here {C[8,8]:.2f}  beats {100*(C[8,8]>far).mean():3.0f} % of shifts  best {C.max():.2f} at ({S[i[1]]},{S[i[0]]})")
f="42615";h,ok=H[f];e=cv2.cvtColor(np.clip(128-h*800,0,255).astype(np.uint8),8);e[~ok]=(60,40,40);T=[cv2.resize(e,None,fx=3,fy=3,interpolation=2)]
for v in("as you set it","K 2 as in the page"):
    B=T[0].copy()
    for q in R[f]["o"][v]:cv2.polylines(B,[np.round((np.array([z for z in q if z])-[900+X0,Y0])*3).astype(np.int32)],False,(230,240,60),2,cv2.LINE_AA)
    cv2.putText(B,v,(8,24),0,.7,(80,255,255),2);T.append(B)
cv2.imwrite("nets/chk.png",np.hstack(T))
