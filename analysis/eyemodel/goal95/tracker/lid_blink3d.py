"""3D player of real lid blinks (Multiface meshes, 12 people, 30 fps, CC BY-NC): one eye, turn with the mouse. The filler skin over the eye opening is removed; the eyeball is DRAWN IN (12 mm ball fitted to the lid edges, then pushed back until the closed lid covers it), not measured.
python -I lid_blink3d.py <MULTIFACE_blink folder>  -> lid_blink3d.html"""
import sys,glob,os,base64,json,numpy as np
D=sys.argv[1]; UP=[2342,2341,2340,2339,2353,2319,2352,2351,2318,2334,2336]; LO=[2346,2316,2328,2329,2322,2324,2330,2347,2331,2332,2338]; out=[]; tri=None
for d in sorted(x for x in glob.glob(D+"/data/*") if os.path.isdir(x)):
    V=np.array([np.fromfile(p,np.float32).reshape(-1,3) for p in sorted(glob.glob(d+"/**/*.bin",recursive=True))])
    if tri is None:
        F=np.array([[int(q.split("/")[0])-1 for q in l.split()[1:4]] for l in open(sorted(glob.glob(d+"/**/*.obj",recursive=True))[0]) if l.startswith("f ")])
        m=V[0]; I=np.where((m[:,0]<-4)&(m[:,0]>-68)&(m[:,1]>8)&(m[:,1]<76)&(m[:,2]>-5))[0]; inn=np.zeros(len(m),bool); inn[I]=1; T=F[inn[F].all(1)]
        ring=set(UP)|set(LO); u,l=set(UP),set(LO); T=np.array([t for t in T if not (set(t)&u and set(t)&l)])           # drop triangles that span the opening
        re=-np.ones(len(m),int); re[I]=np.arange(len(I)); tri=re[T]; up=re[UP]; lo=re[LO]
    P=V[:,I]; E=P[:,np.r_[up,lo]].reshape(-1,3); c=E.mean(0)-[0,0,8]
    for _ in range(60): r=E-c; n=np.linalg.norm(r,axis=1); c=c+np.linalg.lstsq(r/n[:,None],n-12.0,rcond=None)[0]
    cl=np.argsort(P[:,up[3:8],1].mean(1)-P[:,lo[3:8],1].mean(1))[:max(3,len(P)//12)]; Q=P[cl][:,tri].mean(2).reshape(-1,3); back=0      # lid skin in the most closed frames: push the ball back until it no longer shows through (folds in the crease ignored)
    while back<5:
        k=(np.hypot(Q[:,0]-c[0],Q[:,1]-c[1])<9)&(Q[:,2]>c[2]+4)
        if np.percentile(np.linalg.norm(Q[k]-c,axis=1),3)>11.7: break
        c=c-[0,0,.1]; back+=.1
    miss=np.abs(np.linalg.norm(E-c,axis=1)-12).mean(); gap=P[:,up[3:8],1].mean(1)-P[:,lo[3:8],1].mean(1)
    print(os.path.basename(d).split("_")[0],"frames",len(P),"ball centre",c.round(1),"ball pushed back %.1f mm, lid edge then %.1f mm off it"%(back,miss),"gap open %.1f closed %.1f"%(np.percentile(gap,95),gap.min()))
    o=P.mean((0,1)); out.append(dict(n=os.path.basename(d).split("_")[0],k=len(P),o=[0,0,0],c=((c-o)).tolist(),g=gap.round(2).tolist(),d=base64.b64encode(np.int16(np.round((P-o)*200)).tobytes()).decode()))
H=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"lid_blink3d_template.html"),encoding="utf8").read()
H=H.replace("/*DATA*/","const N=%d,TRI=%s,UP=%s,LO=%s,PEOPLE=%s;"%(len(I),json.dumps(tri.ravel().tolist()),json.dumps(up.tolist()),json.dumps(lo.tolist()),json.dumps(out)))
open(D+"/lid_blink3d.html","w",encoding="utf8").write(H); print("points",len(I),"triangles",len(tri),"MB %.1f"%(len(H)/1e6))
