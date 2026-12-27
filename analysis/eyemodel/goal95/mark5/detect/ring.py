# circle something in the page while I ask about it: ring.py frame cropx0 cropy0 cropx1 cropy1 halfwidth "label" "question". Stays running and removes the circle at Valentin's next message.
import sys,json,time,numpy as np
f=int(sys.argv[1]);x0,y0,x1,y1,w=map(float,sys.argv[2:7]);a=np.array([x0+900,y0]);b=np.array([x1+900,y1]);c=(a+b)/2;d=(b-a)/2;L=np.hypot(*d);d/=L;n=np.array([-d[1],d[0]]);t=np.linspace(0,2*np.pi,49)[:-1]
P=(c+np.outer(np.cos(t),d)*(L+w)+np.outer(np.sin(t),n)*w).round(1).tolist()
put=lambda m,**k:json.dump(dict(marks=m,id=str(time.time()),**k),open("claude.json","w"))
nv=lambda:sum('"who": "valentin"' in l for l in open("chat.jsonl",encoding="utf8"))
n0=nv();put([dict(frame=f,pts=P,label=sys.argv[7],closed=True)],frame=f)
open("chat.jsonl","a",encoding="utf8").write(json.dumps({"who":"claude","at":time.time(),"text":sys.argv[8]})+"\n")
while nv()==n0:time.sleep(1)
put([]);print("circle removed")
