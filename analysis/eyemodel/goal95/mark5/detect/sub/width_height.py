# does focus width agree with the height found from motion? along each lash: median fitted sigma per point over frames, against height above the eye there. separate frames for each (first half: height, second half: width). controls: heights of other lashes; position in the picture alone
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/sub/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
import pickle,numpy as np,os
import fan_eye as E
W=pickle.load(open("sub/detect/fan_data.pkl","rb"));B=pickle.load(open("sub/detect/fan_width.pkl","rb"));good=pickle.load(open("clean/detect/fan_data.pkl","rb"));rng=np.random.default_rng(0);k_=sys.argv[1] if len(sys.argv)>1 else "1"
for c in(0,1,2,4):
    E.BALL[:]=np.array(E.G["T"][c])+[-2.78,0,0];V=W[c];ks=[k for k in V if k in good[c]];fr=sorted({f for k in ks for f in V[k]});h1=fr[:len(fr)//2];h2=fr[len(fr)//2+2:];ks=[k for k in ks if sum(f in V[k] for f in h1)>=5 and sum(f in V[k] for f in h2)>=4]
    if len(ks)<4:print("clip",c+1,"too few lashes",len(ks));continue
    o=E.Obs(V,ks,h1);best=None
    for s in(0,2,3,5):
        try:C,P=E.start(V,ks,h1,s,False);C,P,j=E.fit(C,P,o)
        except np.linalg.LinAlgError:continue
        if best is None or j<best[0]:best=(j,C,P)
    C=best[1];N=6;u=np.linspace(0,1,N);BZ=np.stack([E.comb(E.K-1,i)*u**i*(1-u)**(E.K-1-i) for i in range(E.K)],1);X=np.einsum("ks,hsd->hkd",BZ,C);H=np.linalg.norm(X,axis=2)-12;Zc=((X+E.BALL-E.POS)@E.FW);uv=E.cam(X)
    S=np.full((len(ks),N),np.nan)
    for a,k in enumerate(ks):
        q=[]
        for f in h2:
            if f in B[c].get(k,{}):s,d,sd=B[c][k][f];s=np.where(sd<.3,s,np.nan);n=len(s);q.append([np.nanmedian(s[max(0,int(i*(n-1)-3)):int(i*(n-1)+4)]) for i in u])
        if q:S[a]=np.nanmedian(q,0)
    g=np.isfinite(S);s,h,z=S[g],H[g],Zc[g];pos=np.c_[np.ones(g.sum()),uv[g],np.broadcast_to(u,S.shape)[g]];rs=lambda y:y-pos@np.linalg.lstsq(pos,y,rcond=None)[0];r=np.corrcoef(s,h)[0,1];rp=np.corrcoef(rs(s),rs(h))[0,1]
    nul=[]
    for _ in range(500):Hn=H[rng.permutation(len(ks))];nul.append((np.corrcoef(s,Hn[g])[0,1],np.corrcoef(rs(s),rs(Hn[g]))[0,1]))
    nul=np.array(nul);print("clip %d, %d lashes, %d points: width against height corr %+.2f (p %.2f) | after taking out picture position %+.2f (p %.2f) | slope %+.2f px per mm | width %.2f px (%.2f-%.2f), camera distance %.1f-%.1f mm"%(c+1,len(ks),g.sum(),r,(abs(nul[:,0])>=abs(r)).mean(),rp,(abs(nul[:,1])>=abs(rp)).mean(),np.polyfit(h,s,1)[0],np.median(s),*np.percentile(s,[10,90]),*np.percentile(z,[5,95])))
