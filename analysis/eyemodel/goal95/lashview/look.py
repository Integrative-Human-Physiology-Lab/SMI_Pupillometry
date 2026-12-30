# what Valentin has on screen now -> now.png
import json,os,cv2,numpy as np,urllib.request as u
import os,sys;sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))));import lashdata as LD
D=LD.DATA+"lashview";m=json.load(open(D+"/now.json"));L=json.load(open(D+"/lines.json"));f=m["frame"];C=dict(known=(255,190,90),new=(60,235,255),two=(40,140,255),open=(168,168,168),seen=(255,190,90),back=(138,224,111),remembered=(255,155,199))
a=cv2.imdecode(np.frombuffer(u.urlopen(f"http://127.0.0.1:8767/v/{m['view']}/{f}.png").read(),np.uint8),1);x0,y0,x1,y1=[int(v) for v in m["box"]];x0,y0=max(x0,0),max(y0,0);x1,y1=min(x1,960),min(y1,1080);k=1400/max(x1-x0,1);k=min(k,1000/max(y1-y0,1));o=cv2.resize(a[y0:y1,x0:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC)
R=L["memory"].get(str(f),[]) if m["lines"]=="memory" else [(L["names"][i],L["kind"][i],l) for i,l in enumerate(L["frames"].get(str(f),[]))] if m["lines"] else []
if R:
    for i,(n,kd,l) in enumerate(R):
        q=((np.array(l)-[x0,y0])*k).round().astype(np.int32);c=C[kd];cv2.polylines(o,[q],False,c,4 if m["lash"]==n else 1,cv2.LINE_AA);p=q[int(len(q)*(.3+.2*(i%3)))];cv2.putText(o,n,(int(p[0])+5,int(p[1])),0,.6,c,1,cv2.LINE_AA)
for i,s in enumerate(m["spots"]):
    if s[2]==f:p=(int((s[0]-x0)*k),int((s[1]-y0)*k));cv2.circle(o,p,9,(255,255,255),2,cv2.LINE_AA);cv2.putText(o,str(i+1),(p[0]+12,p[1]+5),0,.7,(255,255,255),2,cv2.LINE_AA)
cv2.imwrite(D+"/now.png",o);print(m)
