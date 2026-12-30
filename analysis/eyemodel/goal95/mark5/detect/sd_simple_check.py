import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
from sd_simple import *
y,x=np.mgrid[:1080,:787].astype(np.float32);rng=np.random.default_rng(0);TH=.03
B={m:simple(mem=m)[0] for m in(0,3)};R=(slice(680,790),slice(330,600))
for m in B:print("memory",m,": empty white below (crop x 330-600, y 680-790) called shadow: ",{f-42699:round(100*float((B[m][f][R]>TH).mean()),1) for f in(42709,42710,42716,42721)},"%")
for a in(.05,.08,.12):
    h={(m,v):[] for m in(0,3) for v in(0,1)}
    for _ in range(4):
        x0,y0=rng.uniform(360,540),rng.uniform(700,725);z=(np.abs(x-x0+(y-y0)*.8)<6)&(np.abs(y-y0)<30)
        for v in(1,0):
            H={f:np.clip(G[f]*(1-a*np.exp(-((x-x0+(y-y0-v*(LID[f]-LID[42721]))*.8)/1.28)**2/2/8**2)*(np.abs(y-y0-v*(LID[f]-LID[42721]))<45)),0,255) for f in FR}
            for m in(0,3):h[m,v].append(100*np.mean(simple(H,m)[0][42721][z]>TH)-100*np.mean(B[m][42721][z]>TH))
    print("planted %2.0f %% dark, frame 22: moving, found %.0f %% without memory, %.0f %% with; standing still %.0f %% / %.0f %%"%(100*a,*[np.mean(h[k]) for k in((0,1),(3,1),(0,0),(3,0))]))
