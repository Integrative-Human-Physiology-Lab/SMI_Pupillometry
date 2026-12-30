# planted shadows below the clump in clip 5 (start behind the clump, slide with the lid, fade along their length); score = share of the planted area below the lashes that comes out blue, minus what was blue there before
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_label2 import *
Q0,O0=full(G,LID,FR);y,x=np.mgrid[:1080,:787].astype(np.float32);t=(42709,42713,42721);rng=np.random.default_rng(0)
for a in(.05,.08,.12):
    A,B,ST=[],[],[]
    for x0 in(470,520,560):
        sl=rng.uniform(-.9,-.3);H={};Z={}
        for f in FR:
            y0=565+(LID[f]-LID[42721]);n=(x-x0-(y-y0)*sl)/np.sqrt(1+sl*sl);r=(y-y0)/110;w=7+5*np.clip(r,0,1);p=np.exp(-n**2/2/w**2)*np.clip((y-y0+20)/20,0,1)*np.clip((1-r)/.4,0,1);H[f]=np.clip(G[f]*(1-a*p),0,255);Z[f]=(p>.6)
        Q,O=full(H,LID,FR)
        for f in t:
            z=Z[f]&~Q0[f]["lash"]&~Q0[f]["bad"]&~O0[f][0];A.append(100*O[f][0][z].mean());ST.append(100*(O[f][1]&~O[f][0])[z].mean())
    print("planted %2.0f %% dark below the clump: found %.0f %% of its area (range %.0f-%.0f), wrongly called still %.0f %%"%(100*a,np.mean(A),min(A),max(A),np.mean(ST)),flush=True)
