import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from f2c import *
G={12:[(462,512),(475,530),(492,546),(515,557),(540,563),(565,564),(592,561)],18:[(462,558),(480,570),(500,581),(525,592),(550,599),(572,603)]}
TP={int(k):np.array(q) for k,q in json.load(open("detect/tipfit_tr.json")).items()}
for f,q in G.items():
    F=42608+f;a=cv2.GaussianBlur(np.log(np.minimum(im(F),170).astype(np.float32)+8),(0,0),1.5);n=cv2.GaussianBlur(cv2.imread(f"v/ucs/{F}.png",0).astype(np.float32)/255,(0,0),1.5);TP[f]=settle(q,a-.8*n)
L=json.load(open("lines.json"))
for f in range(12,19):L["lines"].append(dict(line=66,n=str(66),view="clip2_open",frame=42608+f,only=1,edge=1,pts=[[round(float(a)+900,1),round(float(b),1)] for a,b in np.array(TP[f])[::2]]))
json.dump(L,open("lines_new.json","w"));z=2;R=[]
for f in range(12,19):
    y0=430 if f==18 else 400 if f==12 else 370
    u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),170)),8)[y0:y0+200,420:700],None,fx=z,fy=z,interpolation=2);e=u.copy();cv2.polylines(e,[((np.array(TP[f])-[420,y0]+.5)*z).astype(np.int32)],0,(80,220,255),1,16);cv2.putText(u,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([u,e]))
R.append(np.zeros_like(R[0]));cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[i:i+2]) for i in range(0,8,2)]))
