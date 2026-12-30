# clumps by rule (dark peaks + watershed at one lid height, labels carried to the others by optical flow between neighbouring lid heights) instead of strips; ball radius RB as a parameter (Meta scans: 12.8).
# Valentin #149: the whole dark lash mass of the picture casts, cut into G groups along the lid by rule, nothing traced. every dark pixel gets a height = 1.36 + rise(distance from the lid) per group, plus the lash tilt from geometry (4.7 deg / 100 px lid); both lamps; one strength >=0 per group. heights + strengths from 7 lid heights, scored on the 8th; control = the whole mass slid along the lid
import sys,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
if __name__=="__main__":
    s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/whole_pattern.py").read();exec(s[s.index("import sys"):s.index("def templates")].replace('if __name__!="__main__":raise SystemExit',""))
    from wp_fit40 import job
    from multiprocessing import Pool
    MM=1/57.4;yy,xx=np.mgrid[:1080:2,:788:2].astype(float);CA=[]
    for i in use:
        f=L.FR[i];net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787].astype(np.float32)/255;net=cv2.resize(cv2.GaussianBlur(net,(0,0),1.),(394,540));d=np.clip(np.nan_to_num(L.DC[i]),0,15)/15;l=np.interp(xx[0],np.arange(787),L.lid[i]);dd=(yy-l[None])*MM;w=net*d*(dd>-.3)*(dd<5)*(~L.OKC[i]);m=w>.03;CA.append((T(np.c_[xx[m],yy[m]]),T(dd[m].clip(0)),T(w[m]),l));print(f,"casting pixels",int(m.sum()),end="; ")
    RB=12.
    def lift(P,h):
        sx=W_-1-(P[...,0]+665);sy=H_-P[...,1];v=FW+RT*((sx-W_/2)/FF)[...,None]+UP*((sy-H_/2)/FF)[...,None];v=v/v.norm(dim=-1,keepdim=True);c=POS-C;q=(v*c).sum(-1);r=RB+h;return c+v*(-q-torch.sqrt((q*q-(c*c).sum()+r*r).clamp(min=1e-3)))[...,None]
    def cast(X,Lp):v=X-Lp;v=v/v.norm(dim=-1,keepdim=True);q=(v*Lp).sum(-1);D=q*q-(Lp*Lp).sum()+RB*RB;o=cam(Lp+v*(-q-torch.sqrt(D.clamp(min=0)))[...,None]);return torch.where((D>0)[...,None],o,torch.full_like(o,-999.))
    IM=[cv2.resize(cv2.createCLAHE(3,(8,8)).apply(np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8)),(394,540),interpolation=cv2.INTER_AREA) for i in use]
    WD=[]
    for c in CA:W=np.zeros((540,394),np.float32);p=(c[0]/2).long().cpu().numpy();W[p[:,1],p[:,0]]=c[2].cpu().numpy();WD.append(W)
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    def clumps(n_,ref=3):
        S=cv2.GaussianBlur(WD[ref],(0,0),6.);pk=peak_local_max(S,min_distance=max(8,int(90/n_**.5/1.6)),num_peaks=n_);m=np.zeros(S.shape,int);m[tuple(pk.T)]=np.arange(1,len(pk)+1);LB={ref:watershed(-S,m,mask=S>.02)};dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        for step in(1,-1):
            i=ref
            while 0<=i+step<8:
                j=i+step;fl=dis.calc(IM[j],IM[i],None);gy,gx=np.mgrid[:540,:394].astype(np.float32);LB[j]=cv2.remap(LB[i].astype(np.float32),gx+fl[...,0],gy+fl[...,1],cv2.INTER_NEAREST).astype(int);i=j
        return [LB[i] for i in use],len(pk)
    print();print("per lid height, share of casting pixels within 200-640: ",[round(float(((c[0][:,0]>200)&(c[0][:,0]<640)).float().mean()),2) for c in CA])
    # 40 profiles: rise a (mm per mm along the picture) x bend b
    AB=[(a,b) for b in(-.15,-.05,.05,.15) for a in(-.2,0.,.2,.4,.6,.8,1.1,1.4,1.8,2.4)];assert len(AB)==40
    def tm(LB,G,dx,tilt=4.7,mirror=False):
        GG=[];BB=[]
        for i in use:
            P,dd,w,l=CA[i]
            x=P[:,0]+dx if not mirror else 2*430-P[:,0]+dx;y=P[:,1]-T(np.interp(P[:,0].cpu().numpy(),xx[0],l))+T(np.interp(x.cpu().numpy(),xx[0],l));p=torch.stack([x,y],-1);x0=P[:,0]
            lb=LB[i][(P[:,1]/2).long().cpu().numpy(),(P[:,0]/2).long().cpu().numpy()];wg=torch.stack([T((lb==g_+1).astype(np.float32)) for g_ in range(G)]);R=[]
            for a,b in AB:
                h=(1.36+a*dd+b*dd**2+dd*np.sin(np.radians(tilt*z[i]))).clamp(.1,9.);X=lift(p,h);I=0
                for lp in("near","far"):
                    s=cast(X,LP[lp])/4;sx,sy=s[:,0],s[:,1];g=((sx>=0)&(sx<196)&(sy>=0)&(sy<269)).float();sx=sx.clamp(0,195.9);sy=sy.clamp(0,268.9);u0,v0=sx.floor(),sy.floor();A=torch.zeros(G,270*197,device=dv)
                    for ex in(0,1):
                        for ey in(0,1):A.index_add_(1,((v0+ey)*197+u0+ex).long(),wg*(w*g*(1-(sx-u0-ex).abs())*(1-(sy-v0-ey).abs()))[None])
                    I=I+A
                I=I.view(G,1,270,197);I=(blur(I,1.2)-blur(I,4.3))[:,0][:,MK[i]];R.append(I-I.mean(1,keepdim=True))
            R=torch.stack(R,1).reshape(G*40,-1);GG.append((R@R.T).cpu().numpy().astype(float));BB.append((R@Y[i]).cpu().numpy().astype(float))
        return np.stack(GG),np.stack(BB)
    pool=Pool(10);t=time.time();SL=[(0,0)]+[(d,0) for d in(-110,-90,-70,-50,-30,30,50,70,90,110)]+[(d,1) for d in(-60,-20,20,60)]
    kept=None
    for n_ in(3,5,8,12):
        LB,G=clumps(n_)
        for RB in(12.,12.8):
            O=pool.map(job,[tm(LB,G,d,mirror=bool(m)) for d,m in SL],chunksize=1);v=np.array([np.mean([q[1] for q in o]) for o in O]);print("%d clumps, ball %.1f: explains %.3f held out (%.3f in the fit) | wrong places median %.3f best %.3f, as good %d of %d | per lid height %s | %.0f s"%(G,RB,v[0],np.mean([-q[0]/7 for q in O[0]]),np.median(v[1:]),v[1:].max(),(v[1:]>=v[0]).sum(),len(v)-1,np.round([q[1] for q in O[0]],2),time.time()-t),flush=True)
        if G in(5,8):
            r=[]
            for RB in(11.5,12.,12.4,12.8,13.2,13.6,14.):r.append("%.1f: %.3f"%(RB,np.mean([q[1] for q in job(tm(LB,G,0))])))
            print("     ball radius",r,flush=True)
        if n_==8:
            v=[]
            for i in(0,3,6):
                rng=np.random.default_rng(1);pal=rng.integers(60,255,(20,3));g=cv2.cvtColor(IM[i],cv2.COLOR_GRAY2BGR).astype(float);l=LB[i];m=(l>0)&(WD[i]>.03);g[m]=.45*g[m]+.55*pal[l[m]%20];y=int(L.lid[i][380]//2)-45;v.append(cv2.resize(g.astype(np.uint8)[y:y+165,60:360],None,fx=2.2,fy=2.2))
            cv2.imwrite("nets/clumps_rule.png",np.hstack(v))
