import os; os.environ["DEV"]="1"; os.environ.setdefault("INIT_T","tmpl_d_K4.npz")
from cs_strands import *
M=Model(np.load(OUT95+os.environ["INIT_T"]),4)
rng=np.random.default_rng(0)
def mk(n):
    x=rng.uniform(50,1400,n); y=np.interp(x,np.arange(Ww),MY); return [(np.stack([x[i]+np.linspace(0,30,NC),y[i]+np.linspace(0,120,NC)],1),1.5,.4) for i in range(n)]
M.up=grow(None,mk(300),4,True); M.lo=grow(None,mk(300),4,False)
for nm in ("full",):
    F=M.fields(); torch.cuda.synchronize(); t=time.time()
    for k in range(30): q=M.render(Rt(M.p[k]),M.p[k,3:6],M.z[k],M.b[k],F); l=(charb(q-obsT[TR[k]])*mskT[TR[k]]).sum(); l.backward()
    torch.cuda.synchronize(); print("s/frame fwd+bwd",(time.time()-t)/30, "grad ok",[float(getattr(M.up,k).grad.abs().mean()) for k in ("c","h","lw","la","lr","m")], M.p.grad.abs().mean())
# finite-difference check of the image gradient w.r.t. a control point and a pose angle
with torch.no_grad():
    g=TR[0]; f=lambda: float((charb(M.render(Rt(M.p[0]),M.p[0,3:6],M.z[0],M.b[0],M.fields())-obsT[g])*mskT[g]).sum())
M.up.c.grad=None; M.p.grad=None; l=(charb(M.render(Rt(M.p[0]),M.p[0,3:6],M.z[0],M.b[0],M.fields())-obsT[g])*mskT[g]).sum(); l.backward()
with torch.no_grad():
    e=torch.randn_like(M.up.c); ad=float((M.up.c.grad*e).sum()); s_=.02; M.up.c+=s_*e; a=f(); M.up.c-=2*s_*e; b=f(); M.up.c+=s_*e; print("dir-deriv c AD/FD",ad,(a-b)/(2*s_))
    ad=float(M.p.grad[0,0]); s_=.005; M.p[0,0]+=s_; a=f(); M.p[0,0]-=2*s_; b=f(); print("rx AD/FD",ad,(a-b)/(2*s_))
