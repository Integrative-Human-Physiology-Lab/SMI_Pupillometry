# 3D view of the lash-following clump fit in the rig geometry (camera, lamps, ball 12.8): real picture draped on eye and lid, clumps at fitted heights, shadows of both lamps, light rays, 4 solutions, shadow removal. solution s = fit s of 4, each without 2 lid heights
import sys,os,base64,json;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect");os.environ["ROOT"]="1";sys.argv=["x","8","32","150"]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/clump_opt_root.py").read();exec(s[:s.index("t=time.time();r=fit(")])
LB,G,r=pickle.load(open("detect/clump_opt_8root.pkl","rb"));PAR=[T(p)[None] for p in r[3]];DA=setup(0,0);AXS=np.stack([-E.RT,E.UP,-E.FW]).astype(np.float32);tv=lambda X:np.asarray(X.detach().cpu().numpy()@AXS.T,np.float32)
b64=lambda a:base64.b64encode(np.ascontiguousarray(a).tobytes()).decode();OUT=[];st=4;gy,gx=np.mgrid[0:1080:st,0:787:st];hh_,ww_=gy.shape;rng=np.random.default_rng(0)
for i in use:
    m=L.M[L.FR[i]]["mean"].astype(np.float32);sm=cv2.GaussianBlur(np.nan_to_num(m),(0,0),1.2);g=sm[::st,::st];bad=~np.isfinite(m[::st,::st]);l=np.interp(gx[0],np.arange(787),L.lid[i]);ab=(gy<l[None]);h=np.where(ab,1.36+np.clip((l[None]-gy)*MM,0,3)*.12,0.);bad|=(gy<l[None]-190)|(gy>l[None]+330)
    ey=(~bad)&(gy>l[None]+60);lo,hi=np.percentile(g[ey],[1,99.5]);cs=lambda q:((q-lo+.25*(hi-lo))/(1.35*(hi-lo))*255).clip(0,255).astype(np.uint8);P=T(np.stack([gx,gy],-1).reshape(-1,2));V=tv(lift(P,T(h.reshape(-1))));d=blur(T(np.nan_to_num(L.D[i]).astype(np.float32))[None,None],1.)[0,0,::2,::2][MK[i]];nm=float((d-d.mean()).norm());o=dict(frame=int(L.FR[i]),v=b64(V),g=b64(cs(g)),bad=b64(bad.astype(np.uint8)),sol=[]);J4=[]
    p,dd,w,gr,sd=DA[i]
    k=torch.as_tensor(np.sort(rng.choice(len(p),min(2600,len(p)),replace=False)),device=dv)
    for q,par in enumerate(PAR):
        J=model(par,DA,[i])[0,0];J4.append(J.cpu().numpy()*nm);a=par[0];hq=(1.36+a[gr,0]*dd+a[gr,1]*dd**2+a[gr,2]*sd+dd*float(np.sin(np.radians(4.7*z[i])))).clamp(.1,9.);X=lift(p,hq);S=[]
        for lp in("near","far"):c=cast(X,LP[lp])+hq[:,None]*a[gr][:,3:5]*57.4*.1;S.append(tv(lift(c,torch.full((len(c),),.12,device=dv)))[k.cpu().numpy()])
        clean=g*np.exp(cv2.resize(J4[-1].astype(np.float32),(ww_,hh_))/100.);sh=cv2.resize(J4[-1].astype(np.float32),(ww_,hh_));e=float(expl(par,DA,[i])[0,0]);o["sol"].append(dict(x=b64(tv(X)[k.cpu().numpy()]),n=b64(S[0]),f=b64(S[1]),c=b64(cs(clean)),unseen=i in FOLD[q],share=round(e,3)))
    o["cl"]=b64((gr[k].cpu().numpy()).astype(np.uint8));J4=np.stack(J4);mk=MK[i].cpu().numpy();cc=np.corrcoef(J4[:,mk]);o["agree"]=round(float(cc[np.triu_indices(4,1)].mean()),2);OUT.append(o);print(L.FR[i],"share explained per solution",[x["share"] for x in o["sol"]],"the four predicted shadow patterns agree r %.2f"%o["agree"],flush=True)
cp=tv((POS-C)[None])[0];H=dict(W=ww_,H=hh_,cam=cp.tolist(),near=tv(LP["near"][None])[0].tolist(),far=tv(LP["far"][None])[0].tolist(),gaze=(np.asarray(L.AX,float).reshape(-1,3)[0]@AXS.T).tolist(),lids=OUT)
print("lamps",H["near"],H["far"],"camera",H["cam"],"heights solution 1, clump mean mm",[round(float(1.36+PAR[0][0,q,0]*2),1) for q in range(G)])
tp=open("detect/view3d_template.html",encoding="utf8").read();open("nets/view3d.html","w",encoding="utf8").write(tp.replace("/*DATA*/",json.dumps(H)))
