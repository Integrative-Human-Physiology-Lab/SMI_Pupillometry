# measuring noise of a lash's place in ONE frame: same frame, same start, fitted twice from separate halves of the pixels (6 px chequerboard). full-picture noise ~ half of their difference. plus picture match of rejected neighbours
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
src=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("us=[np.linspace")[0];exec(src)
s2=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_long2.py").read();s2=s2[s2.index("def place("):s2.index('\nif __name__=="__main__":')]
s2=s2.replace("def place(","def placeh(").replace("lam=(.02,.05,.02),margin=45):","lam=(.02,.05,.02),margin=45,half=0):").replace("M=grow(8);","yy_,xx_=torch.meshgrid(torch.arange(H,device=dev)+int(lo[1]),torch.arange(Wd,device=dev)+int(lo[0]),indexing='ij');cb=(((yy_//6+xx_//6)%2)==half).float();M=grow(8)*cb;")
assert "half=0" in s2 and "cb=" in s2;exec(s2)
OA=pickle.load(open("detect/strand_all.pkl","rb"))["OUT"];HG=[h for h in sorted(OA) if OA[h]["corr"]>=.7];r=np.random.default_rng(0);hs_=sorted(r.permutation(HG)[:72]);D2=[];Df=[];OF=[]
for i in range(0,len(hs_),12):
    hs=hs_[i:i+12];im=[cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0) for h in hs];G=dict(m=G0["m"],C=[OA[h]["C"] for h in hs]);a=placeh(C,G,im,ini,half=0);b=placeh(C,G,im,ini,half=1)
    for j,h in enumerate(hs):D2.append([((x[j]-y[j])*n[j]).sum(-1).mean() for x,y,n in zip(a["X"],b["X"],a["N"])]);Df.append([np.abs(((x[j]-y[j])*n[j]).sum(-1)).mean() for x,y,n in zip(a["X"],b["X"],a["N"])])
Df=np.array(Df);print("two halves of the same picture differ by, px across the hair: mean %.2f median %.2f -> noise of the full picture ~ %.2f mean, %.2f median"%(Df.mean(),np.median(Df),Df.mean()/2,np.median(Df)/2));print("per lash, noise of the full picture:",(np.array(Df).mean(0)/2).round(2).tolist())
import os
ALL={int(f[:-4]):d for d in("fresh","fresh2") for f in os.listdir(d) if f.endswith(".png")};nb=sorted({h+d for h in HG for d in(1,-1,2,-2) if h+d in ALL and h+d not in HG});nb=nb[::3][:72];co=[]
def aff_(X):A=np.concatenate(X);Q=np.c_[np.concatenate(C)-G0["m"],np.ones(len(A))];return np.linalg.lstsq(Q,A,rcond=None)[0]
sh=[]
for i in range(0,len(nb),12):
    hs=nb[i:i+12];s=[min(HG,key=lambda q:abs(q-h)) for h in hs];im=[cv2.imread(f"{ALL[h]}/{h}.png",0) for h in hs];q=place(C,dict(m=G0["m"],C=[aff_(OA[k]["X"]) for k in s]),im,ini,sched=(6.,4.,2.5,1.5),s1=200);co+=q["corr"].tolist();sh+=[float(cv2.Laplacian(cv2.GaussianBlur(I[330:700,250:740],(0,0),1.5),cv2.CV_32F).std()) for I in im]
sg=[float(cv2.Laplacian(cv2.GaussianBlur(cv2.imread(f"{ALL[h]}/{h}.png",0)[330:700,250:740],(0,0),1.5),cv2.CV_32F).std()) for h in HG[::4] if h in ALL]
print("rejected neighbours: picture match 10/50/90 %",np.percentile(co,[10,50,90]).round(2),"| sharpness rejected %.2f, accepted %.2f"%(np.median(sh),np.median(sg)));print("DONE")
