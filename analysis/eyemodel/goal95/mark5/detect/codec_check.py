# what the recorder's H.264 did in the lash area: exact copies of the previous frame per 16x16 block, block edges, frame size, distance from the last full frame; does lash placing noise follow them?
import numpy as np,cv2,os,pickle
pk=[l.strip().split(",") for l in open("nets/ptypes.csv")];sz=np.array([int(q[1]) for q in pk]);key=np.array(["K" in q[2] for q in pk]);ki=np.nonzero(key)[0];print("full frames every",np.unique(np.diff(ki),return_counts=True),"| size full %d, others %d bytes (10/90 %%: %s)"%(np.median(sz[key]),np.median(sz[~key]),np.percentile(sz[~key],[10,90]).round()))
D=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D["OUT"];HG=[h for h in sorted(OUT) if OUT[h]["corr"]>=.7];ex=lambda h:("fresh2/" if h>=56000 else "fresh/")+f"{h}.png"
# crop x = raw - 900 -> block grid offset 900 % 16 = 4 ; rows start at 0
ox=(-900)%16;same=[];res=[];R=[]
for h in HG:
    if not os.path.exists(ex(h-1)) or not os.path.exists(ex(h)):continue
    a=cv2.imread(ex(h),0).astype(int);b=cv2.imread(ex(h-1),0).astype(int);X=np.concatenate(OUT[h]["X"]);bl=set((int((y)//16),int((x-ox)//16)) for x,y in X)
    s=[(np.abs(a[r*16:r*16+16,ox+c*16:ox+c*16+16][2:-2,2:-2]-b[r*16:r*16+16,ox+c*16:ox+c*16+16][2:-2,2:-2]).max()==0) for r,c in bl];same.append(np.mean(s));f=h-49380;R.append((h,np.mean(s),f-ki[np.searchsorted(ki,f,"right")-1],sz[f]))
R=np.array(R);print("lash frames checked",len(R),"| share of blocks under a lash that are an exact copy of the previous frame: median %.2f, 90 %% %.2f"%(np.median(same),np.quantile(same,.9)))
# block edges: jump across 4/8/16 grid lines against jump elsewhere
J4=[];J0=[]
for h in HG[::6]:
    a=cv2.imread(ex(h),0).astype(float)[350:650,250:700];d=np.abs(np.diff(a,2,axis=1));c=(np.arange(d.shape[1])+1+250+900)%4;J4.append(d[:,(c==0)|(c==3)].mean());J0.append(d[:,(c==1)|(c==2)].mean())
print("extra step at 4-px block edges: %.2f against %.2f inside (ratio %.2f)"%(np.mean(J4),np.mean(J0),np.mean(J4)/np.mean(J0)))
R_=pickle.load(open("detect/lash_blink.pkl","rb"));E=np.abs(R_["E"]).mean((1,2));H=np.array(R_["H"]);f=H-49380;ok=(f>0)&(f<len(sz));H,E,f=H[ok],E[ok],f[ok];since=f-ki[np.searchsorted(ki,f,"right")-1];from scipy.stats import spearmanr
print("model error of a frame against: frames since the last full one r %.2f (p %.2f), size of the frame r %.2f (p %.3f)"%(*spearmanr(since,E),*spearmanr(sz[f],E)))
