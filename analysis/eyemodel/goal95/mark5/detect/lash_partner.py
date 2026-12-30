# KnotResolver / WhiskEras question "which lower piece belongs to which upper piece?" answered by MOVEMENT over many frames. test with known answer: lashes cut in two, 12 px taken out, halves followed on their own
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/strand_em.py").read().split("def run(start=None)")[0])
Dn=pickle.load(open("detect/strand_all.pkl","rb"));OA=Dn["OUT"];HH=[h for h in sorted(OA) if OA[h]["corr"]>=.65];PC=[];TAG=[]
for i,c in enumerate(C):
    if len(c)>=30:m=len(c)//2;PC+=[c[:m-3],c[m+3:]];TAG+=[(i,0),(i,1)]
    else:PC.append(c);TAG.append((i,2))
Fp=fit(PC,G0,Ic,reg=(0.,.05));ip={k:Fp[k] for k in("st","sg","dp")};nP=len(PC);R={}
print("pieces",nP,"frames",len(HH),flush=True)
for a in range(0,len(HH),12):
    hs=HH[a:a+12];G=dict(m=G0["m"],C=[OA[h]["C"] for h in hs]);q=place(PC,G,[cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0) for h in hs],ip,lam=(.002,.02,.02))
    for j,h in enumerate(hs):R[h]=dict(X=[x[j] for x in q["X"]],N=[n[j] for n in q["N"]],B=[S.fwd(G,j,c) for c in PC],corr=float(q["corr"][j]))
pickle.dump(dict(R=R,PC=PC,TAG=TAG,ip=ip),open("detect/lash_partner.pkl","wb"));print("DONE",flush=True)
