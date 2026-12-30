import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import sd_final as F
from sd_label2 import *
R={f:cv2.imread(f"f/{f}.png",0)[:,:787] for f in FR};Q0,O0=F.run(FR,R);y,x=np.mgrid[:1080,:787].astype(np.float32);rng=np.random.default_rng(1);t=(42709,42713,42721)
print("traced lash points: lash %.0f %%, shadow %.0f %%"%tuple(100*np.mean([m[lines(f)&~Q0[f]["bad"]].mean() for f in FR if lines(f) is not None]) for m in [0]) if 0 else "traced lash points: lash %.0f %%, shadow %.0f %%"%(100*np.mean([Q0[f]["lash"][lines(f)&~Q0[f]["bad"]].mean() for f in FR if lines(f) is not None]),100*np.mean([O0[f][0][lines(f)&~Q0[f]["bad"]].mean() for f in FR if lines(f) is not None])))
print("clean white (crop x 330-600, y 690-780) called shadow, mean over frames 10-24: %.1f %%, worst %.1f %%"%(lambda v:(np.mean(v),max(v)))([100*O0[f][0][690:780,330:600].mean() for f in FR]))
for a in(.05,.08,.12):
    A=[]
    for x0 in(470,520,560):
        sl=rng.uniform(-.9,-.3);H={};Z={}
        for f in FR:
            y0=565+(LID[f]-LID[42721]);n=(x-x0-(y-y0)*sl)/np.sqrt(1+sl*sl);r=(y-y0)/110;w=7+5*np.clip(r,0,1);p=np.exp(-n**2/2/w**2)*np.clip((y-y0+20)/20,0,1)*np.clip((1-r)/.4,0,1);H[f]=np.clip(R[f]*(1-a*p)+rng.uniform(0,1,p.shape),0,255).astype(np.uint8);Z[f]=p>.6
        Q,O=F.run(FR,H)
        for f in t:z=Z[f]&~Q0[f]["lash"]&~Q0[f]["bad"]&~O0[f][0];A.append(100*O[f][0][z].mean())
    print("planted %2.0f %% below the clump: found %.0f %% (range %.0f-%.0f)"%(100*a,np.mean(A),min(A),max(A)),flush=True)
