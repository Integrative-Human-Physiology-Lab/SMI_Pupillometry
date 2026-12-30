# clean averages of clip 1 + fresh frames at each lid height, all lined up on one clip 1 frame per height -> detect/lid_means.pkl, nets/lid_means.png
import sys,os;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import cv2,numpy as np,pickle;from collections import defaultdict
LD=pickle.load(open("detect/layer_data.pkl","rb"));G=defaultdict(list)
for d in("fresh","fresh2"):
    if os.path.exists(f"detect/{d}.pkl"):
        for h,q in pickle.load(open(f"detect/{d}.pkl","rb")).items():
            if q["cc"]>=.68:G[q["f"]].append((d,h,q["M"],q["cc"]))
O={};im=[]
for f in sorted(G,key=lambda f:LD[f]["lid"][500]):
    if len(G[f])<6:continue
    T=np.minimum(cv2.imread(f"f/{f}.png",0)[:,:787],190).astype(np.float32);S=[]
    for d,h,M,_ in G[f]:
        w=np.minimum(cv2.warpAffine(cv2.imread(f"{d}/{h}.png",0),M,(787,1080),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderValue=0),190).astype(np.float32);w[w<1]=np.nan;S.append(w*np.nanmedian(T[400:700,300:700])/np.nanmedian(w[400:700,300:700]))
    S=np.stack(S);n=len(S);A=np.nanmedian(S,0);o=np.argsort([h for _,h,*_ in G[f]]);a,b=np.nanmedian(S[o[:n//2]],0),np.nanmedian(S[o[n//2:]],0);hp=lambda x:(lambda x:cv2.GaussianBlur(x,(0,0),2)-cv2.GaussianBlur(x,(0,0),14))(np.nan_to_num(x,nan=100).astype(np.float32));l=LD[f]["lid"];yy,xx=np.mgrid[:1080,:787];z=(yy>l[None]+110)&(yy<l[None]+200)&(xx>300)&(xx<620)
    r=np.corrcoef(hp(a)[z],hp(b)[z])[0,1];O[f]=dict(mean=A,a=a,b=b,n=n,moments=len({h//60 for _,h,*_ in G[f]}),lid=l);print(f,"lid y %.0f"%l[500],"frames",n,"moments",O[f]["moments"],"| below the lashes, first against second half of the time: r %.2f"%r)
    y=int(l[380])-10;v=cv2.createCLAHE(3,(6,6)).apply(np.nan_to_num(A).clip(0,255).astype(np.uint8))[y:y+280,180:700];v=v.copy();cv2.putText(v,f"{f} n={n} r={r:.2f}",(6,20),0,.55,255,1,16);im.append(v)
pickle.dump(O,open("detect/lid_means.pkl","wb"));im+=[np.zeros_like(im[0])]*(-len(im)%3);cv2.imwrite("nets/lid_means.png",np.vstack([np.hstack(im[i:i+3]) for i in range(0,len(im),3)]))
