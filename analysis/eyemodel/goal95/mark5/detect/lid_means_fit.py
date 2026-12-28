# clean averages at several lid heights: lash lines redrawn on them; per lash one lamp + tip height + rise chosen on all lid heights but one, scored on the one left out; against slid / mirrored placements through the same search. rival: streak pattern glued to the lid. receiver = white of the eye (12 mm ball; gazes are mixed in the averages)
import sys;sys.path.insert(0,"detect")
import pickle,numpy as np,cv2,fan_eye as E,shadow_heights as SH;from subpix_real import ridgepath
E.BALL[:]=np.array(E.G["T"][0])+[-2.78,0,0];M=pickle.load(open("detect/lid_means.pkl","rb"));V=pickle.load(open("detect/fan_data.pkl","rb"))[0];LD=pickle.load(open("detect/layer_data.pkl","rb"));good=pickle.load(open("clean/detect/fan_data.pkl","rb"))[0];FR=sorted(M,key=lambda f:M[f]["lid"][500]);n=len(FR);AX=np.array([-1.,0,0]);u=np.linspace(0,1,24);TIP=np.arange(1.5,8.01,.1);CD=[(l,r,t) for l in("near","far") for r in(1.,2.) for t in TIP]
D=[];OK=[];DS=[]
for f in FR:
    A=np.nan_to_num(M[f]["mean"],nan=100).astype(np.float32);g=np.log(A+4);d=100*(cv2.GaussianBlur(g,(0,0),16)-cv2.GaussianBlur(g,(0,0),2));d=np.clip(d,-15,15);ok=LD[f]["ok"];D.append(d[::2,::2]);OK.append(ok)
P={}
for k in V:
    if k not in good:continue
    q=[]
    for f in FR:
        v=V[k];ff=f if f in v else min(v,key=lambda x:abs(x-f))
        if abs(ff-f)>3:q.append(None);continue
        p=SH.rs(v[ff] if v[ff][0,1]<=v[ff][-1,1] else v[ff][::-1],60);q.append(SH.rs(ridgepath(cv2.GaussianBlur(np.nan_to_num(M[f]["mean"],nan=100).astype(np.float32),(0,0),.7),p,2.2,R=5.)[0]))
    if sum(x is not None for x in q)>=5:P[k]=q
def table(q):
    S=np.full((len(CD),n),np.nan);N=np.zeros((len(CD),n))
    for i,p in enumerate(q):
        if p is None:continue
        for j,(l,r,t) in enumerate(CD):
            s=np.round(SH.cast(E.lift(p,1.36+(t-1.36)*u**r),np.array(E.G["L"][l],float),AX)/2).astype(int);g=(s[:,0]>=0)&(s[:,0]<394)&(s[:,1]>=0)&(s[:,1]<540);s=s[g];g=OK[i][s[:,1],s[:,0]];N[j,i]=g.sum();S[j,i]=D[i][s[g,1],s[g,0]].sum()
    return np.nan_to_num(S),N
def loo(q,full=False):
    S,N=table(q);num=den=0;ch=[]
    for i in range(n):
        T=np.arange(n)!=i;c=S[:,T].sum(1)/np.sqrt(N[:,T].sum(1)+20);c[N[:,T].sum(1)<20]=-9;j=c.argmax()
        if c[j]<=-9:continue
        num+=S[j,i];den+=N[j,i];ch.append(CD[j])
    return (num/den if den>=12 else np.nan,ch)
lid=[M[f]["lid"] for f in FR]
def slide(q,dx,mir,mid):
    o=[]
    for i,p in enumerate(q):
        if p is None:o.append(None);continue
        L=lambda x:np.interp(x,np.arange(787),lid[i]);x,r=p[:,0],p[0,0];X,R=(2*mid-x+dx,2*mid-r+dx) if mir else (x+dx,r+dx);o.append(np.c_[X,p[:,1]-L(r)+L(R)])
    return o
def job(k):
    q=P[k];mid=np.median([p[12,0] for p in q if p is not None]);a,ch=loo(q);w=np.array([loo(slide(q,d,False,mid))[0] for d in list(range(-160,-29,5))+list(range(30,161,5))]+[loo(slide(q,d,True,mid))[0] for d in range(-120,121,6)]);w=w[np.isfinite(w)];return k,a,ch,w
if __name__=="__main__":
    from multiprocessing import Pool
    print(n,"lid heights,",len(P),"lashes")
    with Pool(3) as p:R=p.map(job,list(P),chunksize=1)
    R=[(k,a,ch,w,(1+(w>=a).sum())/(1+len(w)) if np.isfinite(a) and len(w)>=20 else 1) for k,a,ch,w in R];R.sort(key=lambda r:r[4])
    for k,a,ch,w,p in R:print(k,"left-out contrast %+.2f | wrong median %+.2f 95%% %+.2f best %+.2f | p %.3f (%d) |"%(a,*( (np.median(w),np.percentile(w,95),w.max()) if len(w) else (np.nan,)*3),p,len(w)),[(c[0],round(float(c[2]),1),int(c[1])) for c in ch])
    pickle.dump((R,P,FR),open("detect/lid_means_fit.pkl","wb"))
