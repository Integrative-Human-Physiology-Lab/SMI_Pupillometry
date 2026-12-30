import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import fan_gpu as G,numpy as np,torch,time;E=G.E;FS=G.FS
z=G.setup(0);L=FS.LAMPS["near"];tot=[]
for i in(5,20,40):
    Y=G.pose(z,z.rows[0],i);P=torch.tensor(Y+E.BALL,dtype=torch.float32);q,ok,mag,gap,sc,_=G.PS.shadow_curve(P,torch.tensor(L,dtype=torch.float32),z.ey);nan=~torch.isfinite(gap).all(1).numpy();part=nan&ok[:,:].numpy().any(1)
    keep=Y[~nan];a=G.logT(Y,z.ey,L);b=G.logT(keep,z.ey,L);g=G.glog(keep,L).cpu().numpy();T=G.pose(z,z.tracked[0],i);qt=G.PS.shadow_curve(torch.tensor(T+E.BALL,dtype=torch.float32),torch.tensor(L,dtype=torch.float32),z.ey);nt=(~torch.isfinite(qt[3]).all(1)).sum().item()
    d=FS.dog(b);h=G.gdog(torch.as_tensor(b,device="cuda")).cpu().numpy();print("frame",i,"row",len(Y),"with a missing point",nan.sum(),"of them partly on the eye",part.sum(),"| CPU all vs CPU without them: max diff %.5f"%abs(a-b).max(),"| CPU vs GPU without them %.5f"%abs(b-g).max(),"| high-pass diff %.5f of %.2f"%(abs(d-h).max(),abs(d).max()),"| tracked lashes dropped",nt,"of",len(T))
