import pickle,numpy as np,cv2
M=pickle.load(open("detect/lid_means2.pkl","rb"));LD=pickle.load(open("detect/layer_data.pkl","rb"));FR=sorted(M,key=lambda f:M[f]["lid"][500]);f=FR[2];e=M[f];print("frame",f,{k:(v.shape if hasattr(v,"shape") else v if np.isscalar(v) else (type(v).__name__,len(v))) for k,v in e.items()})
x0,x1,y0,y1,S=190,787,430,735,3;c=cv2.createCLAHE(3,(8,8));T=lambda a:cv2.cvtColor(cv2.resize(c.apply(a)[y0:y1,x0:x1],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR)
a=T(np.nan_to_num(e["mean"]).clip(0,255).astype(np.uint8));b=T(cv2.imread(f"f/{f}.png",0)[:,:787])
for q,s in((a,"average of many frames (what I showed)"),(b,"one single frame, %d"%f)):cv2.rectangle(q,(0,0),(820,44),(0,0,0),-1);cv2.putText(q,s,(12,31),0,.95,(255,255,255),2,cv2.LINE_AA)
cv2.imwrite("nets/sharp_view.png",np.vstack([a,b]))
