# all of Valentin's lashes snapped to the line, then moved into common frames with the measured lash motion
from snap import *
m=json.load(open("marks.json"));I={h:i for i,(c,h) in enumerate(V.L)}
def mv(P,f,g):
    P=np.array(P,np.float32)+np.float32([900,0])
    if f==g:return P-[900,0]
    u,v=V.field(2*I[f]+1,P[:,:1],P[:,1:]);u,v=V.field(2*I[g],u,v);return np.c_[u,v]-[900,0]
S={}
for q in m.values():
    if q.get("kind")!="lash":continue
    f=int(list(q["keys"])[0]);p,e=snap(f,rs(np.array(q["keys"][str(f)])-[900,0],25),7);S[q["name"]]=(f,p);print(q["name"],f,"snap moved %.1f px"%e)
print("state",{f:V.G["state"][I[f]] for f in(42703,42706,42712,42716,42728)})
g=42716;N=list(S)
dist=lambda A,B:np.hypot(*(rs(A,80)[:,None]-rs(B,300)[None]).transpose(2,0,1)).min(1)
old=[(t["n"],t["frame"],mv(np.array(t["pts"])-[900,0],t["frame"],g)) for t in json.load(open("lines.json"))["lines"] if t["frame"] in(42704,42716)]
for a in N:
    A=mv(S[a][1],S[a][0],g)
    for b in N:
        if b>a:d=dist(A,mv(S[b][1],S[b][0],g));print(a,b,"share within 6 px %.2f, median apart %.1f"%((d<6).mean(),np.median(d)))
    for n,fr,L in old:
        d=dist(A,L)
        if (d<6).mean()>.3:print("   ",a,"~ my",n,fr,"%.2f"%(d<6).mean())
R=[];C=[(94,224,94),(255,170,40),(80,220,255),(255,120,255)]
for g in(42703,42706,42716,42728):
    a=cv2.cvtColor(cv2.createCLAHE(2.5,(6,6)).apply(np.minimum(im(g),170)),8);z=3.4;P={n:mv(p,f,g) for n,(f,p) in S.items()};c=np.concatenate(list(P.values()));x0,y0=int(c[:,0].mean())-130,int(c[:,1].mean())-120;b=cv2.resize(a[y0:y0+240,x0:x0+270],None,fx=z,fy=z,interpolation=2);d=b.copy()
    for i,(n,p) in enumerate(P.items()):q=((p-[x0,y0]+.5)*z).astype(np.int32);cv2.polylines(d,[q],0,C[i],2,16);cv2.putText(d,n[5:]+("*" if S[n][0]==g else ""),tuple(int(v) for v in q[-1]+[4,14]),0,.8,C[i],2,16)
    cv2.putText(b,str(g),(8,28),0,1,(255,255,255),2,16);R.append(np.hstack([b,d]))
cv2.imwrite("nets/chk.png",np.vstack(R))
