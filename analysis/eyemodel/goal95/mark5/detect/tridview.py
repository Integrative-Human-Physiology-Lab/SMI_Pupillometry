import json,cv2,numpy as np
o=json.load(open("_test/trid.json"));print({int(k)-42608:(v if isinstance(v,str) else (v["state"],[(q[0],q[2]) for q in v["l"]])) for k,v in o.items()})
L8=[[q["line"],q["view"],True,q["pts"]] for q in json.load(open("lines.json"))["lines"] if q["view"]=="clip2" and q["line"] in(12,18,19,14,17)]
o["42616"]["l"]=L8
C={12:(80,220,255),18:(120,255,120),19:(255,160,120),14:(200,200,200),17:(200,200,200),71:(255,120,255),72:(255,120,255)};T=[]
for n in(8,31):
    g=cv2.imread("f/%d.png"%(42608+n),0);l=o[str(42608+n)]["l"];A=np.vstack([np.array(q[3])-[900,0] for q in l if q[0] in(12,18,19)]);x0,y0=(A.min(0)-70).astype(int);x1,y1=(A.max(0)+70).astype(int);x0=max(x0,0);y0=max(y0,0);x1=min(x1,790);print(n,x0,y0,x1,y1)
    a=cv2.createCLAHE(3,(4,4)).apply(np.minimum(g,190)[y0:y1,x0:x1]);s=900/max(x1-x0,y1-y0);a=cv2.cvtColor(cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC),8);b=a.copy()
    for q in l:
        p=((np.array(q[3])-[900+x0,y0])*s).astype(int);cv2.polylines(b,[p],False,C[q[0]],2,cv2.LINE_AA);cv2.putText(b,"%d"%q[0],tuple(int(v) for v in p[-1]+[4,14]),0,.8,C[q[0]],2)
    for v,t in((a,"raw"),(b,"lines")):cv2.putText(v,"clip 2 frame %d %s"%(n,t),(8,26),0,.8,(80,255,255),2);v=cv2.copyMakeBorder(v,0,900-v.shape[0],0,900-v.shape[1],0);T.append(v)
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])]))
