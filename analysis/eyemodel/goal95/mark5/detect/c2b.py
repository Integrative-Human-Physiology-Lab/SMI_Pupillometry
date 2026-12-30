import sys;sys.argv=["x"];exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/c2.py").read().split("for f in(42617")[0])
g=np.mean([flat(f) for f in(42621,42622,42623,42624,42625)],0);g=cv2.GaussianBlur(g,(0,0),sigmaX=1.5,sigmaY=7);M=[]
for n,x0,y0,y1 in(("1",450,508,665),("2",506,515,665),("3",564,525,640)):
    xs=np.arange(x0-22,x0+17);ys=np.arange(y0,y1);v=-g[y0:y1,xs[0]:xs[-1]+1]-.00002*np.abs(xs-x0);c=v[0].copy();B=[];d=np.abs(xs[:,None]-xs[None])
    for i in range(1,len(ys)):t=c[None]-.004*d-1e3*(d>1);b=t.argmax(1);B.append(b);c=t.max(1)+v[i]
    k=[int(c.argmax())]
    for b in B[::-1]:k.append(int(b[k[-1]]))
    x=cv2.GaussianBlur(xs[k[::-1]].astype(np.float32)[None],(0,0),6)[0];p=np.c_[x,ys][::8];S=[]
    for f in range(42615,42637):
        h=flat(f);on=h[ys,x.astype(int)].mean();side=np.mean([h[ys,(x+s).astype(int)].mean() for s in(-24,24)]);S.append((f,round(float(100*(side-on)),1)))
    print("line",n,"x",x[0].round(),"->",x[-1].round(),"darker than 24 px beside, % per frame",S);M.append((n,p))
cl=np.array([(312,385),(300,430),(302,480),(322,522),(362,526),(392,485),(412,447),(392,412),(362,386)],float)
P=[]
for f in range(42621,42626):
    P+=[dict(frame=f,pts=(p+[900,0]).round(1).tolist(),label="Line "+n) for n,p in M]+[dict(frame=f,pts=(cl+[900,0]).tolist(),closed=True,label="Striped shadow")]
json.dump(P,open("detect/c2_marks.json","w"));f=42625;a=cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(f),170)),8);z=2.6;u=cv2.resize(a[370:690,260:660],None,fx=z,fy=z,interpolation=2);e=u.copy()
for q in P[-4:]:cv2.polylines(e,[((np.array(q["pts"])-[1160,370]+.5)*z).astype(np.int32)],bool(q.get("closed")),(240,140,255),1,16)
cv2.imwrite("nets/chk.png",np.hstack([u,e]))
