import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from stripes import *
O=json.load(open("detect/stripes.json"))
S={8:{"S1":[(331,530),(330,550),(329,570),(327,588)],"S2":[(363,524),(360,545),(356,570),(351,592)],"S3":[(396,558),(389,582),(380,608),(368,632)],"S4":[(463,588),(460,612),(455,638),(449,660)]},11:{"S1":[(334,522),(332,543),(330,565),(327,584)],"S2":[(363,530),(361,547),(357,565),(353,580)],"S3":[(393,532),(388,553),(382,574),(375,594)],"S4":[(466,573),(463,588),(460,603),(456,616)]}}
for f in S:
    for k,q in S[f].items():
        q=rs(settle(q,-EE[f]*3),25);O[k][str(f)]=q.round(2).tolist()
        g=9 if f==8 else 10;O[k][str(g)]=carry(g,q,0)[0].round(2).tolist()
for k in O:O[k].pop("12",0);O[k].pop("7",0)
json.dump(O,open("detect/stripes2.json","w"));R=[]
for f in(8,9,10,11):
    y0=480;u=cv2.resize(cv2.cvtColor(cv2.createCLAHE(3,(6,6)).apply(np.minimum(im(42608+f),190)),8)[y0:y0+200,240:500],None,fx=2.2,fy=2.2,interpolation=2);e=u.copy()
    for k,c_ in zip(O,((120,230,120),(80,220,255),(255,190,90),(200,140,255))):cv2.polylines(e,[((np.array(O[k][str(f)])-[240,y0]+.5)*2.2).astype(np.int32)],0,c_,2,16)
    cv2.putText(u,"frame %d"%f,(6,22),0,.7,(80,255,255),2);R.append(np.hstack([u,e]))
cv2.imwrite("nets/chk.png",np.vstack([np.hstack(R[:2]),np.hstack(R[2:])]))
