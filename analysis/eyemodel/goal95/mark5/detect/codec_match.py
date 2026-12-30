# which planted setting looks like the real video (equal blocks .004, noise left .78 grey)? and its lag for lashes of 4 / 8 grey
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/codec_lag.py").read();exec(s[:s.index('print("lag along')])
def left(V):
    n=[]
    for t in range(5,55,3):e=V[t+1].astype(float)-V[t];g=e-cv2.GaussianBlur(e,(0,0),2);n.append(1.4826*np.median(np.abs(g))/2**.5)
    return np.median(n)
f=np.r_[8:58,66:T];print("real: equal .004 (lashes) / .018 (all), noise left .78")
for jit in(.3,.7,1.5):
    for noise in(1.,1.5,2.,2.5,3.,4.):
        for qp in(23,26,29):
            q=[]
            for sd in range(2):V,mv=run(noise,jit,sd);v=enc(V,qp)[0][:T];E=cen(v,mv)-cen(V,mv);q.append((skip(v),left(v),*E[:,f].mean(1)))
            q=np.mean(q,0);lag=q[2:].reshape(4,3);ok=q[0]<.03 and .55<q[1]<1.05
            print("%s jitter %.1f noise %.1f QP %d: equal %.3f, noise left %.2f | lag 4 grey %s | 8 grey %s"%("MATCH" if ok else "     ",jit,noise,qp,q[0],q[1]," ".join("%+.2f"%v for v in lag[:,0])," ".join("%+.2f"%v for v in lag[:,1])),flush=True)
