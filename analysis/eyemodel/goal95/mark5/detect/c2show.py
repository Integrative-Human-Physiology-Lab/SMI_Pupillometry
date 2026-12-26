import warnings;warnings.filterwarnings("ignore")
from c2lamp_core import *
M=[dict(q) for q in json.load(open("detect/c2_marks.json")) if q["frame"]==42625];Q=[("?15","Line 1","Lash A"),("?12","Line 2","Lash B"),("?20","Line 3","Lash C")];R=[];u=24
a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);z=2.4;X=(280,330,720,700);v=cv2.resize(a[X[1]:X[3],X[0]:X[2]],None,fx=z,fy=z,interpolation=2);e=v.copy();k=lambda p:((np.asarray(p)-X[:2]+.5)*z).astype(np.int32)
for l,n,t in Q:
    P=S2[l][f];r=DE(lambda q:cost(LN[n],P,q,u,"near")+.05*abs(q[2]),[(0,8),(0,10),(-2,2)],maxiter=40,popsize=10,seed=0,polish=False);s=castH(P,hh(r.x),u,"near");print(t,l,n,round(float(r.fun),1),r.x.round(1))
    cv2.polylines(e,[k(LN[n])],0,(240,140,255),4,16);cv2.polylines(e,[k(s)],0,(230,240,95),2,16);cv2.polylines(e,[k(P)],0,(60,160,255),2,16);cv2.putText(e,t[-1],tuple(int(w) for w in k(P)[0]),0,.8,(80,255,255),2,16);M.append(dict(frame=f,pts=(P+[900,0]).round(1).tolist(),label=t))
json.dump(dict(marks=M),open("detect/c2_ptr2.json","w"));cv2.imwrite("nets/chk.png",np.hstack([v,e]))
