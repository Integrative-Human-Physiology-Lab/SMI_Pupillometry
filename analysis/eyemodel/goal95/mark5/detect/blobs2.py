# shadow shapes, steady over time: detector maps of all tracked frames lined up on 42716 (motion of the whole shadow patch), averaged, cut into shapes once, carried back to each frame
from blobs import *
M={int(k):v for k,v in json.load(open("detect/mass5.json")).items() if not v["lost"]};f0=42716
def sim(a,b):return cv2.estimateAffinePartial2D(np.float32(a),np.float32(b),method=cv2.LMEDS)[0]
A={f:sim(np.vstack(M[f0]["cs"]),np.vstack(M[f]["cs"])) for f in M};print("frames",sorted(A)[0],"-",sorted(A)[-1],"largest move px",round(max(float(np.linalg.norm(A[f]@[330,600,1]-np.array([330,600]))) for f in A),1))
S=[];G=[];C=[]
for f in A:
    w=lambda z:cv2.warpAffine(z.astype(np.float32),A[f],(960,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP);z=np.load(D+f"detect/maps/{f}.npz");S.append(w(z["shadow"]));C.append(w(z["clump"]));G.append(w(np.minimum(im(f),190)))
s=np.mean(S,0);hit=np.mean(np.array(S)>40,0);g=np.median(G,0);cl=np.mean(C,0)
def cut(m,b,dist,amin):
    b=cv2.morphologyEx(b.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8));e=cv2.GaussianBlur(cv2.distanceTransform(b,cv2.DIST_L2,5),(0,0),4);p=peak_local_max(e,min_distance=dist,labels=b.astype(int),exclude_border=False);k=np.zeros(b.shape,int);k[tuple(p.T)]=range(1,len(p)+1);L=watershed(-e,k,mask=b>0);O=[]
    for i in range(1,L.max()+1):
        z=(L==i).astype(np.uint8)
        if z.sum()<amin:continue
        c=max(cv2.findContours(z,0,1)[0],key=cv2.contourArea)[:,0].astype(float);w=11;q=np.r_[c[-w:],c,c[:w]];t=np.c_[[np.convolve(q[:,j],np.ones(w)/w,"same") for j in(0,1)]].T[w:-w]
        ring=(cv2.dilate(z,np.ones((25,25)))>0)&(cv2.dilate(z,np.ones((7,7)))==0)&(cl<60);O.append(dict(p=t[::3].tolist(),area=int(z.sum()),seen=float(hit[z>0].mean()),dark=float(1-np.median(g[z>0])/np.median(g[ring])) if ring.sum()>50 else None,c=t.mean(0).round().tolist()))
    return sorted(O,key=lambda o:o["c"][0])
sm=cv2.GaussianBlur(s,(0,0),2);O=cut(sm,(sm>55)&(cl<110),24,500)
for i,o in enumerate(O):print(i+1,"area",o["area"],"in %.0f%% of frames"%(100*o["seen"]),"darker than around",None if o["dark"] is None else "%.0f%%"%(100*o["dark"]),o["c"])
json.dump(dict(A={str(f):A[f].tolist() for f in A},shapes=O),open("detect/shapes5.json","w"));R=[]
for f in(42710,42716,42718,42723):
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(f),170)),8);X=(60,400,787,800);z=1.8;u=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z);e=u.copy()
    for i,o in enumerate(O):
        k=((np.c_[o["p"],np.ones(len(o["p"]))]@A[f].T-X[:2]+.5)*z).astype(np.int32);cv2.polylines(e,[k],1,(255,170,40),2,16);cv2.putText(e,str(i+1),tuple(int(v)-6 for v in k.mean(0)),0,.7,(80,255,255),2,16)
    cv2.putText(u,str(f),(8,26),0,.8,(255,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack(R[1:]))
