import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from f2c import *
F=42624;a=cv2.GaussianBlur(np.log(np.minimum(im(F),170).astype(np.float32)+8),(0,0),1.5);n=cv2.GaussianBlur(cv2.imread(f"v/ucs/{F}.png",0).astype(np.float32)/255,(0,0),1.5)
G={"A":[(585,520),(605,535),(630,560),(655,590),(680,617),(705,640),(726,658)],"B":[(599,468),(610,490),(625,515),(645,540),(660,563),(678,583),(692,598)],"C":[(622,472),(645,497),(668,520),(690,545),(715,566),(745,582),(775,593)],"D":[(618,440),(645,458),(670,474),(695,489),(720,502),(745,513)]}
T={k:settle(q,a-.8*n) for k,q in G.items()};json.dump({k:np.array(q).round(2).tolist() for k,q in T.items()},open("detect/tri16.json","w"))
z=3;x0,y0=470,390;W,H=317,300;C={"A":(120,230,120),"B":(80,220,255),"C":(255,190,90),"D":(200,140,255)}
u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(F),170)),8)[y0:y0+H,x0:x0+W],None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC);e=u.copy()
for k,q in T.items():
    q=((np.array(q)-[x0,y0]+.5)*z).astype(np.int32);cv2.polylines(e,[q],0,C[k],2,16);p=tuple(int(v) for v in q[len(q)*2//3]+[8,-10])
    for c,t in(((0,0,0),6),(C[k],2)):cv2.putText(e,k,p,0,1,c,t,16)
for t in(u,e):cv2.rectangle(t,(0,0),(150,38),(0,0,0),-1);cv2.putText(t,"frame 16",(8,28),0,.9,(255,255,255),2,16)
cv2.imwrite("nets/lines_16.png",np.hstack([u,np.full((u.shape[0],10,3),255,np.uint8),e]))
