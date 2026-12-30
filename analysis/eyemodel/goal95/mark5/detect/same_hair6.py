"""Depth ORDER from the lid motion: 6 lashes (65, 66 = K's edge, 67, 68, 71, 72) seen before (frame 8) and after the blink (frame 40), one stiff lid motion for all.
For every imposed difference 'trident depth minus K depth at the crossing' the rest is refitted; if the misfit has a clear lowest point, the motion fixes the order. Repeated leaving out each lash, and with made-up data where the answer is known."""
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from same_hair import *
N=["65","66","67","68","71","72"];Q40={str(x["line"]):sub(x["pts"]) for x in json.load(open("lines.json"))["lines"] if x["frame"]==42648 and x.get("only")}
AF={k:rs(Q40[k],50) for k in N};BE={k:rs(sub(B[k]),50) for k in N};BE["71"]=rs(sub(E["71"]),60);BE["72"]=rs(sub(E["72"]),60);u=np.linspace(0,1,50)
def model(x,names,AF):
    R=Ro.from_rotvec(np.radians(x[:3])).as_matrix();o={}
    for i,k in enumerate(names):z=x[6+3*i]+x[7+3*i]*(2*u-1)+x[8+3*i]*(1-(2*u-1)**2);o[k]=proj(lift(AF[k],z)@R.T+x[3:6])
    return o
def cross(x,names):      # depth of 71 at its end minus depth of 66 where it passes there
    i,j=names.index("66"),names.index("71");s=float(u[np.hypot(*(AF["66"]-AF["71"][-1]).T).argmin()]);f=lambda c,v:c[0]+c[1]*(2*v-1)+c[2]*(1-(2*v-1)**2);return f(x[6+3*j:9+3*j],1.)-f(x[6+3*i:9+3*i],s)
def solve6(names,BE,AF,D=None,starts=((-20,0),(-8,0),(8,0),(20,0)),x0=None):
    best=None
    def res(x):
        o=model(x,names,AF);r=[]
        for k in names:
            p=rs(o[k],200);b=rs(BE[k],200);n=min(len(p),len(b));a=np.hypot(*dist(BE[k],p).T);c=np.hypot(*dist(rs(o[k],50),b).T);r+=[np.sort(a)[:40]/1.5/6,np.sort(c)[:40]/1.5/6]          # ends may differ in length: worst 20 % of points ignored
        z=x[6:].reshape(-1,3);r+=[(x[1:3])/8,x[3:6]/.8,(z[:,0]-69)/3,z[:,1]/2.5,z[:,2]/1.5]
        if D is not None:r.append([(cross(x,names)-D)/.05])
        return np.concatenate(r)
    for s,t in starts if x0 is None else [(None,None)]:
        x=np.r_[s,t,0,0,0,0,np.tile([69,0,0],len(names))].astype(float) if x0 is None else x0;f=LS(res,x,loss="soft_l1",x_scale=np.r_[5,5,5,.3*np.ones(3),np.tile([1,1,1],len(names))],max_nfev=60);best=f if best is None or f.cost<best.cost else best
    return best
def profile(names,BE,AF,Ds=(-4,-2,-1,1,2,4)):return [round(float(solve6(names,BE,AF,D).cost),2) for D in Ds]
if __name__=="__main__":
    f=solve6(N,BE,AF);o=model(f.x,N,AF);print("free fit: misfit %.2f, trident minus K at the crossing %+.1f mm (+ = trident behind K)"%(f.cost,cross(f.x,N)),"px",{k:round(float(np.median(np.hypot(*dist(BE[k],rs(o[k],200)).T))),1) for k in N},"turn",f.x[:3].round(1),"shift",f.x[3:6].round(2),flush=True)
    Ds=(-4,-2,-1,1,2,4);print("imposed trident minus K, mm:",Ds);print("all lashes   ",profile(N,BE,AF),flush=True)
    for k in("65","67","68","72"):n=[q for q in N if q!=k];print("without",k,"  ",profile(n,BE,AF),flush=True)
    rng=np.random.default_rng(0)
    for D in(-2,2):          # known answer: 3D made with this order, 1.5 px smooth noise
        g=solve6(N,BE,AF,D);t=model(g.x,N,AF);S={k:rs(t[k]+np.c_[[np.convolve(rng.normal(0,5,70),np.ones(21)/21,"valid") for _ in(0,1)]].T ,50) for k in N};print("made up, true %+d"%D,profile(N,S,AF),flush=True)
