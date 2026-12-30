# fair check of the owner of the piece below K: in EVERY version "?" and 18 are carried down to K's middle line, so only the part from there on differs
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from run_tree import *
import run_tree as RT
def below(F,n,src="?e",dst="?"):
    k=np.array(K[str(n)])-[900,0];q=F[src][0].cpu().numpy();s=rs(q,300);g=np.interp(s[:,0],k[:,0],k[:,1])-s[:,1];i=int(np.argmax(g<0)) if (g<0).any() else 299;p=rs(s[:i],NP)
    t=np.gradient(p,axis=0);t/=np.hypot(*t.T)[:,None];F[dst]=(T_(p),T_(np.c_[-t[:,1],t[:,0]]));return i
print("? cut at K, sample of 300:",{n:below(FR[n],n) for n in FR},"18:",{n:below(FR[n],n,"18e","18") for n in FR})
out={}
for ow in("?","18","67","free","none"):
    M=Tree("joins" if ow!="67" else "straight on",ow);r,im,tr=run(M);out[ow]=dict(fit=tr,test=r.tolist(),z=M.z.tolist(),names=M.names,rho=torch.sigmoid(M.rho).tolist());np.save("detect/owner2_%s.npy"%ow.replace("?","q"),np.array(im));print("piece below K belongs to %-5s fit %.2f unseen: all %.2f, crossing %.2f"%(ow,tr,r[:,0].mean(),r[:,2].mean()),r[:,2].round(2).tolist(),flush=True);json.dump(out,open("detect/owner2.json","w"))
