from link import *
D,v=pickle.load(open("final.pkl","rb"));A=[];q=[];rng=lambda f,*r:any(a<=f<=b for a,b in r)
for c in range(5):
    for f in range(CL[c][0],CL[c][1]+1):
        if rng(f,(42627,42635),(42733,42738),(42994,43001)) or f not in D[c]:st=0
        elif rng(f,(50018,50026),(42636,42650),(42974,42993),(43002,43008),(63453,63530)):st=1
        else:st=2
        q.append(st)
        if f not in D[c]:A+=[np.zeros((ny,nx,2))]*2;continue
        m=Map(*D[c][f]);A.append(m(NG)-NG);A.append(inv(m,None,NG)-NG)
A=np.array(A);print("largest move",np.abs(A).max());a=np.round(A*8).clip(-32767,32767).astype("<i2");json.dump(dict(nx=nx,ny=ny,sp=SP,x0=BX,y0=BY,k=8,state=q,data=base64.b64encode(a.tobytes()).decode()),open("../phone_trace/site/motion.json","w"));print(os.path.getsize("../phone_trace/site/motion.json")/1e6,"MB",{s:q.count(s) for s in(0,1,2)})
# round trip as the page does it: clip 1 line -> frame -> back
P=np.vstack([np.array(p)-o for k,p in S.items() if k.startswith("0|")]);i=0;e=[]
for n in range(len(q)):
    if q[n]:y=P+at(A[2*n],P);z=y+at(A[2*n+1],y);e.append(np.linalg.norm(z-P,axis=1).max())
print("round trip max px: median %.2f worst %.2f"%(np.median(e),max(e)))
json.dump([S[f"0|50009|{l}"] for l in range(1,6)],open("../phone_trace/seed.json","w"))
