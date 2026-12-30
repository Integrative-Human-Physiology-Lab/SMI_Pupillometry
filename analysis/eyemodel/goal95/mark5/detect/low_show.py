import pickle,json,numpy as np,cv2
d=pickle.load(open("nets/low_strands.pkl","rb"));L=[c for c in d["O"]["main","as it was"]];f=d["G"]["main"]["ref"];L=sorted([c for c in L if c[:,0].mean()>380],key=lambda c:c[0,0]);Z=2.6;x0,x1,y0,y1=330,787,690,1070
I=cv2.createCLAHE(2.,(8,8)).apply(cv2.imread(f"f/{f}.png",0));a=cv2.cvtColor(cv2.resize(I[y0:y1,x0:x1],None,fx=Z,fy=Z,interpolation=cv2.INTER_CUBIC),8);a=np.clip(a*1.25,0,255).astype(np.uint8);b=a.copy();P=[(80,200,255),(120,235,120),(255,190,90),(220,140,255),(110,130,255),(240,240,90)];used=[]
for n,c in enumerate(L):
    q=((c-[x0,y0]+.5)*Z).round().astype(np.int32);cv2.polylines(b,[q],False,P[n%6],2,cv2.LINE_AA)
for n,c in enumerate(L):
    q=(c-[x0,y0]+.5)*Z;best=None
    for t in(0,len(q)-1,len(q)//2,len(q)//4,3*len(q)//4):
        for o in((0,-14),(-34,0),(12,0),(0,28)):
            p=q[t]+o;p=np.clip(p,[4,24],[b.shape[1]-40,b.shape[0]-6]);m=min([np.hypot(*(p-u)) for u in used]+[99])
            if best is None or m>best[0]+1:best=(m,p)
        if best[0]>34:break
    p=best[1];used.append(p)
    for col,w in(((0,0,0),6),(P[n%6],2)):cv2.putText(b,str(n+1),tuple(int(v) for v in p),0,.85,col,w,cv2.LINE_AA)
cv2.imwrite("nets/which_wrong.png",np.vstack([a,np.full((8,a.shape[1],3),255,np.uint8),b]));json.dump(dict(frame=f,version="as it was",lines=[c.tolist() for c in L]),open("nets/which_wrong.json","w"));print(len(L),a.shape)
