# where does the page's 12 mm eyeball end in the picture? Camera ray tangent to the ball = its visible edge
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,views as V
g=json.load(open("geom.json"));pos,fw,rt,up=(np.array(g[k],float) for k in("pos","fwd","rt","up"));W,H,F=g["W"],g["H"],g["F"];T5=json.load(open("detect/trident5.json"));X=json.load(open("detect/long5.json"))
def proj(P):c=P-pos;z=c@fw;return np.c_[W-1-(W/2+F*(c@rt)/z)+235-900,H-(H/2+F*(c@up)/z)]
def edge(C,R):
    d=C-pos;D=np.linalg.norm(d);n=d/D;a=np.cross(n,[0,1,0]);a/=np.linalg.norm(a);b=np.cross(n,a);c0=pos+n*(D-R*R/D);r=R*np.sqrt(1-(R/D)**2);t=np.linspace(0,2*np.pi,400)[:,None];return proj(c0+r*(np.cos(t)*a+np.sin(t)*b))
I=[]
for c,f in((4,42718),(4,42708),(1,42613),(3,63490)):
    C=np.array(g["T"][c],float);im=cv2.imread(f"f/{f}.png")
    for R,col in((12,(80,255,255)),(13.5,(80,160,255))):cv2.polylines(im,[np.round(edge(C,R)*16).astype(np.int32)],True,col,2,16,4)
    fr=proj((C+[0,0,-12.])[None])[0];e=edge(C,12);print("clip",c+1,"eye centre",C.round(2),"front of the ball at crop",fr.round(),"right edge at crop x %.0f"%e[:,0].max(),"px per mm there %.0f"%(F/np.linalg.norm(C-pos)))
    if c==4:
        for q in list(T5[str(f)].values())+[X[str(f)]["19"]]:cv2.polylines(im,[np.round((np.array(q)-[900,0])*16).astype(np.int32)],False,(217,122,255),2,16,4)
    cv2.putText(im,"clip %d frame %d"%(c+1,f),(20,60),0,1,(80,255,255),2);I.append(im)
cv2.imwrite("nets/chk.png",cv2.resize(np.vstack([np.hstack(I[:2]),np.hstack(I[2:])]),None,fx=.7,fy=.7,interpolation=3))
