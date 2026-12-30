import pickle,numpy as np,cv2,json;from move import M,TOP
B="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/blend/";L=pickle.load(open(B+"lines_0.5.pkl","rb"));S=[]
FR=json.load(open(M+"frames.json"));Fs={c:[f for k,f in FR if k==c] for c in range(5)}
for c,I in((0,(27,29,31)),(1,(20,21,23)),(2,(47,49,51)),(4,(33,35,37))):
    for i in I:
        f=Fs[c][i];im=cv2.imread(f"{M}f/{f}.png",0)[:,:787];m=np.load(f"{B}maps/{f}.npy").max(0).astype(np.float32);m=cv2.resize(1/(1+np.exp(-m)),(960,1080))[:,:787];n=len(L[f]);y=int(np.clip(TOP[f][:787].min()-60,0,640));a=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(im),8);d=cv2.cvtColor((m*255).astype(np.uint8),8)
        for q in L[f]:cv2.polylines(a,[np.asarray(q)[:,:2].round().astype(np.int32)],False,(0,220,255),2,cv2.LINE_AA)
        z=np.vstack([a[y:y+440],d[y:y+440]]);cv2.putText(z,f"clip {c} frame {i}: {n} lines",(10,34),0,1,(80,80,255),3);S.append(cv2.resize(z,(520,581),interpolation=cv2.INTER_AREA));print(c,i,n)
cv2.imwrite("lows.png",np.vstack([np.hstack(S[i:i+4]) for i in range(0,12,4)]))
