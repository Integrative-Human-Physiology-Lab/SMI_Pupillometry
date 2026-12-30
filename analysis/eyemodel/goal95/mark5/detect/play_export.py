# data for nets/play.html: casting points, geometry, real pictures, streak targets, masks, the repaired search's answer on all 8 lid heights
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read())
import json,base64,os
DI=dic(D14);Yf[:]=REAL;ks,st,sc=search(DI,REAL,list(use),S=256);o=sc.argsort(descending=True);par,e=polish(ks[o],st[o],D14,list(use),G14,n=12,steps=250);print("all 8 heights: score %.3f"%e)
with torch.no_grad():ex=expl(par,D14,list(use))[0];J=model(par,D14,list(use))[0]
b=lambda a:base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
pj=lambda im,q=80:base64.b64encode(cv2.imencode(".jpg",im,[1,q])[1].tobytes()).decode();c_=lambda v:v.detach().cpu().numpy()
H=[];NRM=[]
for i in use:
    d_=blur(T(np.nan_to_num(L.D[i]).astype(np.float32))[None,None],1.)[0,0,::2,::2][MK[i]];NRM.append((d_-d_.mean()).norm())
for n,i in enumerate(use):
    p,dd,w,g,sd=D14[i];k=c_(w)>.06;M=np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8);H.append(dict(p=b((c_(p)[k]).astype(np.float32)),dd=b(c_(dd)[k].astype(np.float32)),w=b(c_(w)[k].astype(np.float32)),g=b(c_(g)[k].astype(np.uint8)),sd=b(c_(sd)[k].astype(np.float32)),n=int(k.sum()),z=float(z[i]),lid=b(np.asarray(L.lid[i],np.float32)[::4]),img=pj(cv2.createCLAHE(3,(8,8)).apply(M)),raw=pj(M),y=b(c_(REAL[n]).astype(np.float32)),m=b(c_(MKS[i]).astype(np.uint8)),nrm=float(NRM[n]),ex=float(ex[n])))
json.dump(dict(H=H,par=c_(par[0]).tolist(),HH=HH,WW=WW,G=G14,RB=float(RB),C=c_(C).tolist(),POS=c_(POS).tolist(),FW=c_(FW).tolist(),RT=c_(RT).tolist(),UP=c_(UP).tolist(),FF=float(FF),W_=int(W_),H_=int(H_),N=c_(LP["N"]).tolist(),T=c_(LP["T"]).tolist()),open("nets/play%s.json"%os.environ.get("AREA",""),"w"));print("nose lamp",LP["N"],"size",os.path.getsize("nets/play%s.json"%os.environ.get("AREA",""))//1024,"KB");s0=D14[use[3]];X=lift(s0[0][:3],torch.full((3,),2.,device=dv));print("check",s0[0][:3].tolist(),X.tolist(),cast(X,LP["N"]).tolist())
