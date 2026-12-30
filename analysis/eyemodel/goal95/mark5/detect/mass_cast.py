# Valentin #149: the whole dark lash mass of the picture casts, cut into G groups along the lid by rule, nothing traced. every dark pixel gets a height = 1.36 + rise(distance from the lid) per group, plus the lash tilt from geometry (4.7 deg / 100 px lid); both lamps; one strength >=0 per group. heights + strengths from 7 lid heights, scored on the 8th; control = the whole mass slid along the lid
import sys,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
if __name__=="__main__":
    s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/whole_pattern.py").read();exec(s[s.index("import sys"):s.index("def templates")].replace('if __name__!="__main__":raise SystemExit',""))
    from wp_fit40 import job
    from multiprocessing import Pool
    MM=1/57.4;yy,xx=np.mgrid[:1080:2,:788:2].astype(float);CA=[]
    for i in use:
        f=L.FR[i];net=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787].astype(np.float32)/255;net=cv2.resize(cv2.GaussianBlur(net,(0,0),1.),(394,540));d=np.clip(np.nan_to_num(L.D[i]),0,15)/15;l=np.interp(xx[0],np.arange(787),L.lid[i]);dd=(yy-l[None])*MM;w=net*d*(dd>-.3)*(dd<5)*(~L.OK[i]);m=w>.03;CA.append((T(np.c_[xx[m],yy[m]]),T(dd[m].clip(0)),T(w[m]),l));print(f,"casting pixels",int(m.sum()),end="; ")
    print();print("per lid height, share of casting pixels within 200-640: ",[round(float(((c[0][:,0]>200)&(c[0][:,0]<640)).float().mean()),2) for c in CA])
    # 40 profiles: rise a (mm per mm along the picture) x bend b
    AB=[(a,b) for b in(-.15,-.05,.05,.15) for a in(-.2,0.,.2,.4,.6,.8,1.1,1.4,1.8,2.4)];assert len(AB)==40
    def tm(G,dx,tilt=4.7,mirror=False):
        ed=np.linspace(180,660,G+1);cen=(ed[1:]+ed[:-1])/2;wd=(ed[1]-ed[0]);GG=[];BB=[]
        for i in use:
            P,dd,w,l=CA[i]
            x=P[:,0]+dx if not mirror else 2*430-P[:,0]+dx;y=P[:,1]-T(np.interp(P[:,0].cpu().numpy(),xx[0],l))+T(np.interp(x.cpu().numpy(),xx[0],l));p=torch.stack([x,y],-1);x0=P[:,0]
            wg=torch.stack([torch.clamp(1-(x0-c).abs()/wd,0,1) for c in cen]) if G>1 else torch.ones(1,len(P),device=dv);R=[]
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
    for G in(1,3,6,10):
        O=pool.map(job,[tm(G,d,mirror=bool(m)) for d,m in SL],chunksize=1);v=np.array([np.mean([q[1] for q in o]) for o in O]);tr=np.mean([-q[0]/7 for q in O[0]]);print("%d groups: explains %.3f held out (%.3f in the fit) | wrong places median %.3f best %.3f, as good %d of %d | per lid height %s | %.0f s"%(G,v[0],tr,np.median(v[1:]),v[1:].max(),(v[1:]>=v[0]).sum(),len(v)-1,np.round([q[1] for q in O[0]],2),time.time()-t),flush=True)
        o=pool.map(job,[tm(G,0,tilt=q) for q in(0,-4.7,9.4)]);print("     tilt 0: %.3f | tilt the wrong way: %.3f | double: %.3f"%tuple(np.mean([r[1] for r in q]) for q in o),"| profile (rise, bend) per group",[AB[k] for k in O[0][0][2]],flush=True)
