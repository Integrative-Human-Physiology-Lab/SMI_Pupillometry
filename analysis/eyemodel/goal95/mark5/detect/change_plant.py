# Valentin #165: is a faint moving lash easier to find by the change between two frames than by its darkness? artificial, recorder-like H.264 (QP 26). null = the same video WITHOUT lashes, same places. movement given (best case for both)
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/codec_plant.py").read();s=s[:s.index("for noise in(")];exec(s)
DK=(3,5,8);L=[(26+i*22.,DK[i%3],1.2,.18+.12*np.sin(i*1.7)) for i in range(15)]
def make2(noise,on,still):
    V=[]
    for t in range(T):
        k=0. if still else .8;I=95+9*mc(tex,[yy+40-k*mv[t,1],xx+40-k*mv[t,0]],order=1)
        if on:
            for l in L:cx=l[0]+l[3]*(yy-S/2)*.35+10*((yy-S/2)/S)**2+mv[t,0];I-=l[1]*np.exp(-.5*((xx-cx)/l[2])**2)
        V.append(np.clip(I+np.random.default_rng(1000+t).normal(0,noise,I.shape),0,255).round().astype(np.uint8))
    return np.array(V)
o=np.arange(-8,8.01,.5);hp=lambda P:P-P.mean(-1,keepdims=True)
def prof(V,l,t,x0t):y,x=path(l,x0t);return hp(mc(V[t].astype(float),[np.repeat(y[:,None],len(o),1),x[:,None]+o],order=1)[:296].reshape(8,37,-1).mean(1))   # 37 px pieces, along the lash
g=lambda d:np.exp(-.5*((o-d)/1.2)**2)
def score(V):
    A=[];B=[];C=[]   # darkness one frame | change between two frames | darkness summed over 9 frames along the movement
    for l in L:
        a=[];b=[];c=[]
        for t in range(4,T-14,6):
            j=t+1+int(np.argmax(np.abs(mv[t+1:t+13,0]-mv[t,0])));d=mv[j,0]-mv[t,0]
            k=hp(-g(0)[None])[0];k/=np.linalg.norm(k);a.append(prof(V,l,t,t)@k);D=prof(V,l,j,t)-prof(V,l,t,t);q=hp((g(0)-g(d))[None])[0];n=np.linalg.norm(q);b.append(D@(q/max(n,1e-6)));c.append(np.mean([prof(V,l,u,u) for u in range(t-4,t+5)],0)@k)
        A.append(np.ravel(a));B.append(np.ravel(b));C.append(np.ravel(c))
    return [np.array(z) for z in(A,B,C)]
print("largest sideways movement inside 12 frames: median %.1f px"%np.median([np.abs(mv[t+1:t+13,0]-mv[t,0]).max() for t in range(4,T-14)]))
print("share of 37-px pieces found at 1 %% false alarms | lash darkness %s grey"%(DK,))
for still,bn in((True,"background still "),(False,"background moves .8 with it")):
    for noise in(1.5,3.):
        for nme,f in(("no compression",lambda v:v),("QP 26",lambda v:enc(v,26)[0])):
            P=score(f(make2(noise,1,still)));N=score(f(make2(noise,0,still)));r=[" ".join("%.2f"%np.mean(p[i::3]>np.quantile(n,.99)) for i in range(3)) for p,n in zip(P,N)]
            both=[];
            z=lambda p,n:(p-n.mean())/n.std();p=z(P[0],N[0])+z(P[1],N[1]);n=z(N[0],N[0])+z(N[1],N[1]);both=" ".join("%.2f"%np.mean(p[i::3]>np.quantile(n,.99)) for i in range(3))
            print("%s, noise %.1f, %-14s: DARK one frame %s | CHANGE %s | both %s | dark, 9 frames summed %s"%(bn,noise,nme,r[0],r[1],both,r[2]),flush=True)
