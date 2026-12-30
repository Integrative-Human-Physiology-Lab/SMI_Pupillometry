# shadow detector v3: motion test. Clip 5 frames 10-24: eye still (<=2 px), lid moves ~45 px. A spot darker now than at another lid height (>=18 px away) = moving = lash or shadow; sharp or very dark = lash; the rest = shadow.
# needs no hour-long lit level, so it also works over the iris side. Controls: same lid height (must give ~0), planted still stripe (must not be called), planted moving stripe (must be called).
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import numpy as np,cv2
FR=list(range(42709,42724));LID=dict(zip(FR,[441,422,415,408,404,403,403,399,399,398,397,395,396,399,413]));SH={42710:(1,1),42711:(1,1),42712:(0,-1),42713:(0,-1),42718:(0,1),42721:(0,1),42722:(0,2),42723:(1,0)}
G={f:cv2.warpAffine(cv2.imread(f"f/{f}.png",0)[:,:787],np.float32([[1,0,-SH.get(f,(0,0))[0]],[0,1,-SH.get(f,(0,0))[1]]]),(787,1080),borderMode=1) for f in FR}
def layers(g):
    m=cv2.medianBlur(g.astype(np.uint8),5).astype(np.float32);s=cv2.GaussianBlur(m,(0,0),2.5);f=cv2.GaussianBlur(m,(0,0),1.)
    thin=(cv2.morphologyEx(f,cv2.MORPH_CLOSE,cv2.getStructuringElement(2,(13,13)))-f)/np.maximum(f,8);gl=cv2.dilate((g>150).astype(np.uint8),np.ones((15,15)))>0;return s,cv2.dilate((thin>.07).astype(np.uint8),np.ones((5,5)))>0,gl
def run(f,GG,dl=(18,999),need=2,t=.05):
    s,thin,gl=layers(GG[f]);O=[layers(GG[k]) for k in FR if dl[0]<=abs(LID[k]-LID[f])<=dl[1] and k!=f]
    if len(O)<need:return None
    A=np.stack([np.where(o[1]|o[2],np.nan,o[0]*np.median(s[690:790,250:520])/np.median(o[0][690:790,250:520])) for o in O]);ref=np.sort(np.nan_to_num(A,nan=-1),0)[-need]   # need-th brightest: two frames must agree
    d=np.where(ref>0,1-s/np.maximum(ref,1),np.nan);d[gl]=np.nan;return d,(d>t)&~thin,thin,ref
R=(slice(560,780),slice(150,640))
if __name__=="__main__":
    print("same-lid control: share of the white called darker than 3 / 5 / 8 %")
    for f in(42716,42719,42721):
        d=run(f,G,(0,4))[0][R];print("  %d: %s"%(f-42699,[round(100*float(np.nanmean(d>t)),2) for t in(.03,.05,.08)]))
    y,x=np.mgrid[:1080,:787].astype(np.float32);rng=np.random.default_rng(0)
    st=lambda x0,y0,a:1-a*np.exp(-((x-x0-(y-y0)*.4)**2)/(2*9**2))*(np.abs(y-y0)<45)
    for a in(.05,.08,.12):
        hit,still=[],[]
        for _ in range(12):
            x0,y0=rng.uniform(300,540),rng.uniform(680,730);z=(np.abs(x-x0-(y-y0)*.4)<7)&(np.abs(y-y0)<35)
            for mv,L in((1,hit),(0,still)):
                H={k:np.clip(G[k]*st(x0+mv*.8*(LID[k]-LID[42721]),y0+mv*(LID[k]-LID[42721]),a),0,255) for k in FR};L.append(100*np.mean(run(42721,H)[1][z])-100*np.mean(run(42721,G)[1][z]))
        print("planted stripe %2.0f %% dark: moving with the lid, found on %.0f %% of its area; standing still, found on %.0f %%"%(100*a,np.mean(hit),np.mean(still)))
    T=[]
    for f in(42709,42710,42721):
        r=run(f,G)
        if r is None:print(f-42699,"no other lid height");continue
        d,sh,th,ref=r;g=G[f].astype(float);a=cv2.cvtColor(np.clip((g-8)*1.7,0,255).astype(np.uint8),8);b=a.astype(float);w=(np.clip((np.nan_to_num(d)-.03)/.12,0,1)*.8*sh)[...,None];b=b*(1-w)+np.array([255,120,20])*w;m=th&(np.nan_to_num(d)>.05);b[m]=b[m]*.5+np.array([50,190,50])*.5
        print("frame %d: other lid heights %d; moving dark on %.1f %% of the area below"%(f-42699,sum(abs(LID[k]-LID[f])>=18 for k in FR),100*sh[R].mean()));ys=slice(400,840);h=np.hstack([a[ys],np.full((440,6,3),255.),b[ys]]).astype(np.uint8);cv2.putText(h,"clip 5 frame %d"%(f-42699),(8,26),0,.8,(80,255,255),2);cv2.putText(h,"blue = dark and moves with the lid, green = sharp (lash)",(805,26),0,.7,(80,255,255),2);T.append(h)
    cv2.imwrite("nets/shadow_detector_v3.png",np.vstack(T))
