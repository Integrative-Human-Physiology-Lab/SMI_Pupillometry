# real frames: fine noise left in flat places and how dark the 42 confirmed lashes are in grey levels (single frames)
import numpy as np,cv2,pickle,os
D=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D["OUT"];HG=[h for h in sorted(OUT) if OUT[h]["corr"]>=.7][::8];dk=[];ns=[]
for h in HG:
    p=("fresh2/" if h>=56000 else "fresh/")+f"{h}.png"
    if not os.path.exists(p):continue
    I=cv2.imread(p,0)[:,:787].astype(np.float32);q=I-cv2.GaussianBlur(I,(0,0),1.5);b=np.array([[q[y:y+16,x:x+16].std() for x in range(100,700,16)] for y in range(600,740,16)]);ns.append(np.quantile(b,.2))
    B=cv2.GaussianBlur(I,(0,0),9)
    for x in OUT[h]["X"]:
        z=np.asarray(x).round().astype(int);z=z[(z[:,0]>5)&(z[:,0]<780)&(z[:,1]>5)&(z[:,1]<1070)]
        if len(z)>5:dk.append(np.median((B-I)[z[:,1],z[:,0]]))
print("real frames: fine noise in flat places %.2f grey | lash darkness against surroundings, grey: 10 %% %.0f, 25 %% %.0f, median %.0f, 75 %% %.0f, 90 %% %.0f"%((np.median(ns),)+tuple(np.quantile(dk,[.1,.25,.5,.75,.9]))))
