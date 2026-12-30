# BLIND TEST (rules fixed 12-28 before looking): clip 1 lashes with frozen height and lamp on fresh frames 50100-56000. contrast along the predicted shadow against slid / mirrored placements of the same lash
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2,gaze,fan_eye as E,shadow_heights as SH
E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0];O=pickle.load(open("detect/fresh.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];LD=pickle.load(open("detect/layer_data.pkl","rb"));u=np.linspace(0,1,24);yy,xx=np.mgrid[:540,:394]*2
F=[];X0={}
for h,q in O.items():
    if q["cc"]<.6:continue
    a=gaze.axis(h);p=gaze.ZP[h]
    if a is None:continue
    ok=cv2.warpAffine(LD[q["f"]]["ok"].astype(np.uint8),np.c_[q["M"][:,:2],q["M"][:,2]/2].astype(np.float32),(394,540))>0;ok&=~q["b"]&(np.hypot(xx+900-p[0],yy-p[1])>415);D=np.where(ok,q["D"],0).astype(np.float32);D=cv2.GaussianBlur(D,(0,0),1.5)-cv2.GaussianBlur(D,(0,0),6);F.append((h,q,a,ok,D))
# clip 1's pattern at the same place of the lid (mean over clip 1 in lid coordinates), moved to each fresh frame
C=[f for f in range(49993,50050) if LD.get(f) is not None];lid={f:np.asarray(LD[f]["lid"],float) for f in C};m=np.mean([lid[f] for f in C],0)[::2][:394]/2;gx,gy=np.meshgrid(np.arange(394,dtype=np.float32),np.arange(540,dtype=np.float32));A=W=0
for f in C:
    k=LD[f]["ok"].astype(np.float32);d=np.where(LD[f]["ok"],LD[f]["D"],0).astype(np.float32);mp=(gx,(gy-m+lid[f][::2][:394]/2).astype(np.float32));A=A+cv2.remap(d,*mp,1);W=W+cv2.remap(k,*mp,1)
P1=np.where(W>=3,A/np.maximum(W,1),0).astype(np.float32);G=[]
for h,q,a,ok,D in F:
    f=q["f"];g=cv2.remap(P1,gx,(gy-lid[f][::2][:394]/2+m).astype(np.float32),1);g=cv2.warpAffine(g,np.c_[q["M"][:,:2],q["M"][:,2]/2].astype(np.float32),(394,540));g=np.where(ok,g,0);g=cv2.GaussianBlur(g,(0,0),1.5)-cv2.GaussianBlur(g,(0,0),6);w=max((g[ok]*D[ok]).sum()/max((g[ok]**2).sum(),1e-6),0) if ok.any() else 0;G.append(D-w*g)
def line(k,f,mode,dx,mid):
    v=V[k];ff=f if f in v else min(v,key=lambda x:abs(x-f));p=SH.rs(v[ff] if v[ff][0,1]<=v[ff][-1,1] else v[ff][::-1]);L=lambda x,g:np.interp(x,np.arange(787),lid[g]);p[:,1]+=L(p[0,0],f)-L(p[0,0],ff);x=p[:,0];r=x[0]
    if mode=="real":return p
    if mode=="mir":X,R=2*mid-x+dx,2*mid-r+dx
    else:X,R=x+dx,r+dx
    return np.c_[X,p[:,1]-L(r,f)+L(R,f)]
def score(k,l,t,mode="real",dx=0):
    mid=np.median([v[len(v)//2,0] for v in V[k].values()]);pr=1.36+(t-1.36)*u;o=[]
    for (h,q,a,ok,D),g in zip(F,G):
        p=line(k,q["f"],mode,dx,mid);p=np.c_[p,np.ones(24)]@q["M"].T;s=np.round(SH.cast(E.lift(p,pr),np.array(E.G["L"][l],float),a)/2).astype(int);i=(s[:,0]>=0)&(s[:,0]<394)&(s[:,1]>=0)&(s[:,1]<540);s=s[i];j=ok[s[:,1],s[:,0]];s=s[j];o.append((D[s[:,1],s[:,0]].sum(),g[s[:,1],s[:,0]].sum(),len(s)))
    return np.array(o,float)
if __name__=="__main__":
    print(len(F),"fresh frames");S={}
    for k,l,t,nm in(("50006:12","far",5.1,"PRIMARY"),("50006:18","far",5.3,"second"),("50006:15","far",3.5,"second"),("50006:102","far",2.4,"second")):
        r=score(k,l,t);W=[score(k,l,t,"slid",d) for d in list(range(-165,-29))+list(range(30,166))]+[score(k,l,t,"mir",d) for d in np.arange(-120,121,1.5)];mm=lambda x,j:x[:,j].sum()/x[:,2].sum() if x[:,2].sum()>=200 else np.nan
        for j,w_ in((0,"raw"),(1,"minus clip 1 pattern")):
            w=np.array([mm(x,j) for x in W]);w=w[np.isfinite(w)];a=mm(r,j);print(nm,k,l,t,"|",w_,"contrast %+.2f | wrong median %+.2f 95%% %+.2f best %+.2f | p %.3f (%d) | frames used %d"%(a,np.median(w),np.percentile(w,95),w.max(),(1+(w>=a).sum())/(1+len(w)),len(w),(r[:,2]>3).sum()))
        S[k]=r
    pickle.dump((S,[x[0] for x in F]),open("detect/fresh_test.pkl","wb"))
