# clip 1: which solutions, which lashes carry the gain, and how sharp is the peak in height and lamp place? + which half of the frames
import sys,os,time;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import fan_gpu as G,numpy as np,torch;E,FS,LN=G.E,G.FS,G.LN;c=int(os.environ.get("CLIPS","1"))-1;z=G.setup(c);f=G.Fast(z);LP=[FS.LAMPS[l] for l in LN];K=len(z.tracked);g=lambda S:f.gain(S);r=lambda v:"%+.1f %s"%(v.mean(),v.round(1))
Ss=[f.draw(f.world(X),LP) for X in z.tracked];print("fit cost",[round(s[0],4) for s in z.sol]);[print("solution",i+1,"alone",r(g(S))) for i,S in enumerate(Ss)];print("mean of all",r(g(sum(Ss)/K)))
A,B=z.tracked[0],z.tracked
for i in range(1,K):d=np.linalg.norm(B[i]-A,axis=2);h=lambda X:np.linalg.norm(X,axis=2)-12;print("solution",i+1,"against 1: tips apart mm",d[:,-1].round(2),"tip heights",h(B[i])[:,-1].round(1),"vs",h(A)[:,-1].round(1))
near=lambda S:S[:,:1]
print("near lamp only, mean:",r(g(near(sum(Ss)/K))),"far only",r(g((sum(Ss)/K)[:,1:2])))
print("leave one lash out:",[(z.ks[z.J[j]],round(g(sum(f.draw(f.world(np.delete(X,j,0)),LP) for X in B)/K).mean(),1)) for j in range(len(A))])
print("one lash alone:",[(z.ks[z.J[j]],round(g(sum(f.draw(f.world(X[j:j+1]),LP) for X in B)/K).mean(),1)) for j in range(len(A))])
def scale(X,h):Y=f.world(X).cpu().numpy();q=Y.reshape(-1,3).astype(float);return torch.as_tensor(E.lift(E.cam(q),h*(np.linalg.norm(q,axis=1)-12)).reshape(Y.shape),dtype=torch.float32,device="cuda")
print("height x",[(round(h,2),round(g(sum(f.draw(scale(X,h),LP) for X in B)/K).mean(),1)) for h in np.arange(.8,1.21,.04)])
print("height x, near lamp and solution 1..",[[(round(h,2),round(g(f.draw(scale(X,h),LP[:1])).mean(),1)) for h in np.arange(.8,1.21,.1)] for X in B])
print("near lamp moved mm (right down each row, up/down between rows):");st=(-4,-2,-1,0,1,2,4)
for b in st:print("  ",b,[round(g(sum(f.draw(f.world(X),[LP[0]+a*E.RT+b*E.UP]) for X in B)/K).mean(),1) for a in st],flush=True)
