# which candidate lashes are real for the model: strength learned in clip 1 only, then on LATER video every lash is placed with all 42 drawn; does the picture get worse where a candidate is left out? control: the same candidates pushed 9 px sideways (learned again in clip 1)
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("us=[np.linspace")[0])
cand=[np.asarray(x[::2],np.float32) for x in pickle.load(open("detect/lash_cand.pkl","rb"))];n0=len(C);OA=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];HG=[h for h in sorted(OA) if OA[h]["corr"]>=.7];r=np.random.default_rng(0);hs_=sorted(int(h) for h in r.permutation(HG)[:60]);im=[cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0) for h in hs_]
def push(x,d):t=np.gradient(x,axis=0);t/=np.maximum(np.hypot(*t.T),1e-6)[:,None];return (x+d*np.c_[-t[:,1],t[:,0]]).astype(np.float32)
def pl(C2,i2):
    co=[];X=[]
    for i in range(0,len(hs_),10):q=place(C2,dict(m=G0["m"],C=[OA[h]["C"] for h in hs_[i:i+10]]),im[i:i+10],i2);co+=q["corr"].tolist();X+=[[x[j] for x in q["X"]] for j in range(len(q["corr"]))]
    return np.array(co),X
def run(C2,nm):   # same scored pixels with and without: "without" = the same list, candidates not drawn
    F=fit(C2,G0,Ic,reg=(0.,.05));on={k:np.array(F[k]) for k in("st","sg","dp")};dp=np.log1p(np.exp(on["dp"])).mean(1);F0_=fit(list(C),G0,Ic,reg=(0.,.05));off={k:np.array(on[k]) for k in on}
    for k in off:off[k][:n0]=np.array(F0_[k])
    off["dp"][n0:]=-12.;a,X=pl(C2,on);b,_=pl(C2,off);print("%s: picture match on later video, same pixels: 22 lashes %.3f, with the extra ones %.3f, better in %d of %d frames"%(nm,np.median(b),np.median(a),(a>b).sum(),len(a)),flush=True);return a,b,dp,X,on
c1,c0,d1,X1,i1=run(list(C)+cand,"%d CANDIDATES"%len(cand));c2,c2o,d2,_,_=run(list(C)+[push(x,9*(1 if i%2 else -1)) for i,x in enumerate(cand)],"CONTROL pushed 9 px aside")
print("strength of the 22 known: median %.3f, weakest %.3f"%(np.median(d1[:n0]),d1[:n0].min()));print("candidate: strength | pushed aside");[print("  N%d length %d: %.3f | %.3f"%(i,2*len(cand[i]),d1[n0+i],d2[n0+i])) for i in range(len(cand))]
pickle.dump(dict(C=list(C)+cand,n0=n0,ini=i1,hs=hs_,X=X1,c=(c0,c1,c2,c2o),d=(d1,d2)),open("detect/lash_add.pkl","wb"));print("ADDED")
