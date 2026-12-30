import pickle,numpy as np,cv2,urllib.request as u,json,os
f=55863;v=lambda k:cv2.imdecode(np.frombuffer(u.urlopen(f"http://127.0.0.1:8767/v/{k}/{f}.png").read(),np.uint8),1)
G=pickle.load(open("D:/Komisaruk_Lab/Iris Study/_cache_one/gui.pkl","rb"));L=pickle.load(open(f"nets/one_{f}.pkl","rb"))["t2"];lb=G["limb"];lx,ly,R=lb["lx"]-900,lb["ly"],lb["R"];up=lambda x:np.polyval(G["up"],x+900)
keep=[];out=[]
for x in L:
    x=np.asarray(x);ins=(np.hypot(x[:,0]-lx,x[:,1]-ly)<R+6)&(x[:,1]>up(x[:,0])+8);bad=ins.mean()>.5 or x[:,0].max()>945;(out if bad else keep).append(x)
print("lines",len(L),"kept",len(keep),"inside pupil/iris or picture border",len(out))
V=v("local");col=[(60,235,255),(255,190,90),(138,224,111),(255,155,199),(40,140,255)];D=lambda b,xs,c=None,w=2:[cv2.polylines(b,[(x*16).round().astype(np.int32)],False,c or col[i%5],w,cv2.LINE_AA,4) for i,x in enumerate(xs)]
a=V.copy();D(a,keep);D(a,out,(60,60,255),1);xs=np.arange(0,950);cv2.polylines(a,[np.c_[xs,up(xs)].round().astype(np.int32)],False,(255,255,255),1,cv2.LINE_AA);cv2.circle(a,(int(lx),int(ly)),int(R),(255,255,0),2,cv2.LINE_AA)
P=[(V,"your frame"),(v("ridge"),"before: Dark lines view"),(v("orient"),"before: Line direction view"),(a,"finder + GUI (red = GUI throws out)")]
o=[]
for p,t in P:q=cv2.resize(p[190:720],None,fx=1.25,fy=1.25,interpolation=cv2.INTER_CUBIC);cv2.putText(q,t,(10,q.shape[0]-14),0,.9,(0,0,0),5,cv2.LINE_AA);cv2.putText(q,t,(10,q.shape[0]-14),0,.9,(255,255,255),2,cv2.LINE_AA);o.append(q)
cv2.imwrite("nets/old_new.png",np.vstack([np.hstack(o[:2]),np.hstack(o[2:])]))
J=json.load(open("../../lashview/lines.json"));J["memory"][str(f)]=[[f"F{i+1}","new",np.round(x[::2] if len(x)>12 else x,1).tolist()] for i,x in enumerate(sorted(keep,key=lambda x:x[:,0].mean()))];json.dump(J,open("../../lashview/l.t","w"));os.replace("../../lashview/l.t","../../lashview/lines.json")
