"""traced | best single tool | mix: found lines on the picture. usage look_exam.py out.png f1 f2 .."""
import sys,pickle,numpy as np,cv2;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import json;R=pickle.load(open("exam.pkl","rb"));M="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/goal95/centreline/mark5/";Q=json.load(open(M+"lines.json"))["lines"];C=[(60,235,255),(255,190,90),(138,224,111),(255,155,199),(40,140,255),(255,255,90),(120,120,255),(200,255,160)];o=[]
for f in map(int,sys.argv[2:]):
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(8,8)).apply(cv2.imread(f"{M}f/{f}.png",0)),8);T=[np.array(q["pts"],float)-[900,0] for q in Q if q["frame"]==f];P=np.concatenate(T);y0,y1=int(max(0,P[:,1].min()-70)),int(P[:,1].max()+70);x0,x1=int(max(0,P[:,0].min()-60)),int(min(787,P[:,0].max()+60));r=[a[y0:y1,x0:x1]]
    for nm,L in(("traced (mine)",T),("lash network",R["lash network (EyelashNet)"][f,1.5][1]),("all tools",R["page: everything"][f,.5][1])):
        b=a.copy();[cv2.polylines(b,[(l*16).round().astype(np.int32)],False,C[i%8],2,cv2.LINE_AA,4) for i,l in enumerate(L)];b=b[y0:y1,x0:x1];cv2.putText(b,f"{nm} {len(L)}",(8,28),0,.8,(255,255,255),2);r.append(b)
    r=np.hstack(r);o.append(cv2.resize(r,(1900,int(r.shape[0]*1900/r.shape[1])),interpolation=cv2.INTER_AREA))
cv2.imwrite(sys.argv[1],np.vstack(o))
