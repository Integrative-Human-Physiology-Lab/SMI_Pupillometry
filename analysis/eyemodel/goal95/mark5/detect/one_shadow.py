# straighten the picture along the predicted shadow of single lashes: frame x sideways offset. a true shadow = a dark line staying at 0 while the lash and the lid-glued pattern drift
import sys,os,pickle;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import fan_gpu as G,numpy as np,torch,cv2;E,FS,PS=G.E,G.FS,G.PS;c=0;z=G.setup(c);f=G.Fast(z);X=z.tracked[1];Y=f.world(X);n=z.n;ey=G.geye();L=torch.as_tensor(FS.LAMPS["near"],dtype=torch.float32,device="cuda");off=np.arange(-24,24.1,1.);out={}
def strip(M,ok,q,o=off):   # M half-res
    d=np.gradient(q,axis=0);t=np.c_[-d[:,1],d[:,0]]/np.maximum(np.hypot(*d.T),1e-6)[:,None];t*=np.sign(t[:,:1]+1e-9);p=(q[:,None]+t[:,None]*o[None,:,None])/2;s=lambda A:cv2.remap(A.astype(np.float32),p[...,0].astype(np.float32),p[...,1].astype(np.float32),1,borderValue=0);w=s(ok.astype(np.float32))>.99;return s(M),w
med=lambda v,w:np.where(w.sum(0)>=.35*len(w),np.where(w,v,0).sum(0)/np.maximum(w.sum(0),1),np.nan)
mid=z.mid;pan=[]
for j,k in enumerate(z.J):
    P=(Y[:,j]+ey.T);q,ok,mag,gap,sc,_=PS.shadow_curve(P,L,ey);q=(q-torch.tensor([665.,0],device="cuda")).cpu().numpy();ok=ok.cpu().numpy();raw=np.full((n,len(off)),np.nan);res=raw.copy();pr=[];gd=[]
    for i in range(n):
        g=ok[i]&(np.arange(G.NP)>=5)
        if g.sum()<6:continue
        u=np.linspace(np.where(g)[0][0],np.where(g)[0][-1],60);qq=np.stack([np.interp(u,np.where(g)[0],q[i][g][:,a]) for a in(0,1)],1);v,w=strip(z.D[i],z.OK[i],qq);raw[i]=med(v,w);b=z.bl[i];gl=z.GL.get((b,i),None)
        if gl is not None:v2,_=strip(z.D[i]-gl,z.OK[i],qq);res[i]=med(v2,w)
        # where the glued pattern would carry the middle frame's shadow, relative to the predicted shadow here
        X0=E.lift(q[mid],0.);gq=E.cam(((X0-z.TM[mid])@z.RM[mid])@z.RM[i].T+z.TM[i]);d=np.gradient(q[i],axis=0);t=np.c_[-d[:,1],d[:,0]]/np.maximum(np.hypot(*d.T),1e-6)[:,None];t*=np.sign(t[:,:1]+1e-9);gd.append((i,np.median(((gq-q[i])*t).sum(1)[g])))
    gd=np.array(gd);m=np.isfinite(raw).all(1)&(np.isfinite(res).all(1));s=np.nanmean(raw[m],0) if m.any() else off*0
    r=np.nanmean(res[m],0) if m.any() else off*0;z0=abs(off)<=2;side=(abs(off)>=7)&(abs(off)<=14);dip=res[:,z0].mean(1)-res[:,side].mean(1);dr=raw[:,z0].mean(1)-raw[:,side].mean(1);dp,dq=dip[m],dr[m]
    if m.sum()>4:print(z.ks[k],"frames",m.sum(),"| glued drift against the shadow %.1f to %.1f px"%(gd[:,1].min(),gd[:,1].max()),"| darkness at the shadow line minus sides: raw %+.2f (dark in %d%%), after glued %+.2f (dark in %d%%) | block means %s | darkest offset raw %+d after glued %+d"%(dq.mean(),100*(dq>0).mean(),dp.mean(),100*(dp>0).mean(),[round(float(np.nanmean(dip[m&(z.bl==b)])),2) for b in range(4) if (m&(z.bl==b)).any()],off[np.argmax(s)],off[np.argmax(r)]),flush=True)
    out[z.ks[k]]=(raw,res,gd,q)
pickle.dump((out,z.fr,off),open("detect/one_shadow.pkl","wb"))
