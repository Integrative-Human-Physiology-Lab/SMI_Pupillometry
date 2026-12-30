"""every view and detector of the marking page against the new finder, on the SAME traced lashes. six frames with full tracings, four clips; a small net per view learns how to read its colours on the other clips, tested on the clip left out.
near = false marks 7-30 px beside the traced lashes (gaps, untraced lashes too); far = false marks > 40 px away, upper part of the picture (skin, iris, pupil, white, shadows). caution: tracings are Claude's, made while looking at some of these views = small help for the old side"""
import sys,json,os,urllib.request as u,numpy as np,cv2,torch;sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet");import clipnet as c;torch.set_num_threads(8);torch.manual_seed(0);rng=np.random.default_rng(0)
FR=[(0,50006),(0,50040),(1,42616),(2,42954),(2,42966),(4,42716)];Q=json.load(open("lines.json"))["lines"];M=json.load(open("marks.json"));bad={(v["line"],v["view"]) for v in M.values() if v.get("kind")=="verdict" and v["says"]=="wrong"};V=sorted(os.listdir("v"));W="D:/Komisaruk_Lab/Iris Study/TOOLS/lash_dirnet/";nets={}
for k,p in(("NEW finder t1","kaggle_clip_out/clip_t1.pt"),("NEW finder t2","t2.pt")):n=c.ClipNet();n.load_state_dict(torch.load(W+p,map_location="cpu",weights_only=True));nets[k]=n.eval()
def rs(x,n=3.):d=np.r_[0,np.cumsum(np.hypot(*np.diff(x,axis=0).T))];q=np.arange(0,d[-1],n);return np.c_[np.interp(q,d,x[:,0]),np.interp(q,d,x[:,1])]
def get(k,f):
    try:
        a=cv2.imdecode(np.frombuffer(u.urlopen(f"http://127.0.0.1:8765/v/{k}/{f}.png",timeout=60).read(),np.uint8),1);return a if a is not None and a.shape[:2]==(1080,960) else None
    except Exception:return None
P={};X={}
for cl,f in FR:
    I=cv2.imread(f"f/{f}.png",0);l=[np.array(q["pts"],float)-[900,0] for q in Q if q["frame"]==f and (q["line"],q["view"]) not in bad];m=np.full((1080,960),255,np.uint8);[cv2.polylines(m,[x.round().astype(np.int32)],False,0,1) for x in l];D=cv2.distanceTransform(m,cv2.DIST_L2,5);p=np.concatenate([rs(x) for x in l]);p=p[(p[:,0]>2)&(p[:,0]<957)&(p[:,1]>2)&(p[:,1]<1077)];y0,y1=max(0,p[:,1].min()-150),min(1079,p[:,1].max()+100);yy,xx=np.mgrid[0:1080,0:960];s=lambda w:np.c_[xx[w],yy[w]][rng.choice(w.sum(),3000,replace=False)];b=(yy>=y0)&(yy<=y1);N1=s(b&(D>7)&(D<30));N2=s(b&(D>40));pts=np.r_[p,N1,N2].round().astype(int);P[f]=(np.r_[np.ones(len(p)),np.zeros(3000),np.full(3000,2)],pts)
    ft=lambda a:np.concatenate([cv2.GaussianBlur(a.astype(np.float32),(0,0),z)[pts[:,1],pts[:,0]].reshape(len(pts),-1) for z in(.8,2.5)],1)
    for k in V:
        a=get(k,f);X[k,f]=None if a is None else ft(a)
    X["raw picture",f]=ft(I)
    for k,n in nets.items():
        q=cv2.resize(I,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA)[:648,:576]
        with torch.no_grad():z=n(c.norm(torch.from_numpy(q.copy()).float()[None,None]/255).expand(1,7,-1,-1))[0,:12].sigmoid().amax(0).numpy()
        X[k,f]=ft(cv2.resize(z,(960,1080))*255)
    print(f,len(l),"lashes",len(p),"points",flush=True)
def test(K):
    o=[]
    for h in sorted({a for a,_ in FR}):
        tr=[f for a,f in FR if a!=h];te=[f for a,f in FR if a==h];g=lambda F:(np.concatenate([np.concatenate([X[k,f] for k in K],1) for f in F]),np.concatenate([P[f][0] for f in F]));a,ya=g(tr);b,yb=g(te);mu,sd=a.mean(0),a.std(0)+1;a,b=[torch.tensor((q-mu)/sd,dtype=torch.float32) for q in(a,b)];y=torch.tensor(ya==1).float();pw=(y==0).sum()/y.sum();O=0
        for seed in range(3):
            torch.manual_seed(seed);n=torch.nn.Sequential(torch.nn.Linear(a.shape[1],24),torch.nn.ReLU(),torch.nn.Dropout(.2),torch.nn.Linear(24,1));op=torch.optim.AdamW(n.parameters(),3e-3,weight_decay=.05)
            for e in range(250):j=torch.randint(0,len(a),(4096,));op.zero_grad();torch.nn.functional.binary_cross_entropy_with_logits(n(a[j])[:,0],y[j],pos_weight=pw).backward();op.step()
            n.eval();O=O+n(b).detach().numpy()[:,0]
        o.append([(O[yb==1]>np.quantile(O[yb==t],.95)).mean() for t in(0,2)])
    return np.array(o)
R=[];OK=[k for k in V if all(X[k,f] is not None for _,f in FR)];print("not on all six frames:",[k for k in V if k not in OK]);DET=[k for k in OK if k in("lashnet","lashnet2","ucs","ourlash","irisnet","clumplines","clumpshadow","lashmix","sam","shadownet","shadowbelow","faintshadow","dirchange","trails","lashfree")];FREE=[k for k in DET if k not in("clumplines","lashmix","clumpshadow","shadowbelow","faintshadow")];PIC=[k for k in OK if k not in DET]
for nm,K in [(k,[k]) for k in ["raw picture"]+OK+list(nets)]+[("ALL PICTURES together",PIC),("ALL DETECTORS together",DET),("detectors that never saw the tracings",FREE),("PAGE: pictures + those detectors",PIC+FREE),("PAGE + NEW t2",PIC+FREE+["NEW finder t2"]),("lashnet + NEW t2",["lashnet","NEW finder t2"]),("lashnet + orient + NEW t2",["lashnet","orient","NEW finder t2"])]:
    r=test(K);R.append((r.mean(),nm,r));
for m,nm,r in sorted(R,key=lambda q:-q[0]):print("%-40s near %.2f  far %.2f | per clip far"%(nm,*r.mean(0)),np.round(r[:,1],2),flush=True)
json.dump([[nm,r.tolist()] for _,nm,r in R],open("detect/page_vs_new.json","w"));print("PAGEDONE")
