# which correction explains the leftover? start = Valentin's two settings. One shared shape + lamp for all frames; then add ONE extra freedom at a time. Fit on even frames, test on odd ones; mirrored clump as control
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()):from c2fit_core import *
import c2cast
EV=[42614,42616,42618,42620,42622,42624];OD=[42613,42615,42617,42619,42621,42623,42625];q0=np.array([1.75,4.0,-.8,-.15,9.]);T00=c2cast.T_.copy()
def run(name,extra,bd,mir=False,seed=0):
    B=[(0,4),(1,7),(-2,2),(-2,2)]+bd
    def one(f,x):
        q=x[:4];lam=x[4] if "lamp" in extra else 9.;dx=(0,0);c2cast.T_[:]=T00
        if "eye" in extra:i=4+("lamp" in extra);c2cast.T_[:2]=T00[:2]+x[i:i+2]
        if "shift" in extra:dx=tuple(x[-2:])
        v=val(f,[*q,lam],"far",mir,dx);c2cast.T_[:]=T00;return v
    r=DE(lambda x:-np.mean([one(f,x) for f in EV])+.03*np.sum(np.square(x[:4]-q0[:4])),B,maxiter=30,popsize=8,seed=seed,polish=False,x0=np.array([*q0[:4],*[9. if (a,b)==(-10,45) else 0. for a,b in bd]]))
    o=[one(f,r.x) for f in OD];print("%-34s%-9s fit %.2f | unseen %.2f  (frames 5-11 %.2f, 13-17 %.2f) %s"%(name,"MIRROR" if mir else "",np.mean([one(f,r.x) for f in EV]),np.mean(o),np.mean(o[:4]),np.mean(o[4:]),r.x.round(1).tolist()),flush=True)
print("Valentin's average, unseen frames %.2f"%np.mean([val(f,q0,"far") for f in OD]))
for m_ in(False,True):
    run("clump shape only",(),[],m_);run("+ lamp height",("lamp",),[(-10,45)],m_);run("+ eye centre (mm)",("eye",),[(-1.,1.),(-1.,1.)],m_);run("+ fixed picture shift (px)",("shift",),[(-24,24),(-24,24)],m_);run("+ lamp and eye centre",("lamp","eye"),[(-10,45),(-1.,1.),(-1.,1.)],m_)
