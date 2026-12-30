import sys,json,numpy as np
sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/goal95_physics")
from px_common import *
from scipy.optimize import least_squares
T=json.load(open("tracks.json"));LN=["K1","K2","K3","N4","N5"];O=np.array([235,0.])
H=np.array([[1404.3,646.3],[1430.8,695.1],[1466.7,719.1],[1453.9,679.5],[1429,642.6],[1390.3,633.5]]);P=np.array([[1259.7,647.8],[1223.1,683.7],[1218.1,720.9],[1250.1,704],[1264.2,684.3],[1265.1,641]])
m=np.load(DAT+"hour_meta.npz")["g"];Q=np.load(DAT+"hour_pose.npz");k=np.where((Q["src"]>=0)&(Q["res"]<6))[0];j=k[np.argmin(np.abs(m[k]-50045))];TG=Pose(*Q["P"][j]).T;print("globe from",m[j],TG.round(2))
A={q:np.array(T["b"]["50017"][q]) for q in LN};B={q:np.array(T["b2"]["50045"][q]) for q in LN}
def two(a,b,D):   # outline of the gap between two lashes in 50045, lower two thirds
    p,q=D[a],D[b];return p,q
def carry(pts):   # hole 50017 -> 50045 with the two lashes that bound it (affine from K2, K3)
    s=np.r_[A["K2"],A["K3"]];d=np.r_[B["K2"],B["K3"]];M=np.linalg.lstsq(np.c_[s,np.ones(len(s))],d,rcond=None)[0];print("carry rms",np.sqrt(((np.c_[s,np.ones(len(s))]@M-d)**2).sum(1).mean()).round(1));return np.c_[pts,np.ones(len(pts))]@M
H2=carry(H);print("hole in 50045",H2.round().tolist())
def lift(p,h):d=rays(p[:,0]-235,p[:,1]);s=np.array([sph(CAM.pos[None],d[i:i+1],TG,12.+h[i])[0][0] for i in range(len(p))]);return CAM.pos+s[:,None]*d
def cast(L,X):d=unit(X-L);s=sph(np.broadcast_to(L,X.shape),d,TG,12.)[0];return proj(L+s[:,None]*d)+O
def fit(L,hole,patch):
    u=(hole[:,1]-hole[:,1].min())/np.ptp(hole[:,1]);best=(np.inf,np.zeros(2))
    def f(p):
        h=np.clip(p[0]+(p[1]-p[0])*u,.05,12);r=cast(L,lift(hole,h))-patch;return np.nan_to_num(r,nan=200.).ravel()/np.sqrt(len(hole))
    for s in((1,3),(2,6),(4,4),(6,9),(3,1)):
        r=least_squares(f,s,bounds=([.1,.1],[10,10]),diff_step=1e-3);e=np.sqrt(2*r.cost)
        if e<best[0]:best=(e,r.x)
    return best
def dirv(a,e,r=60.):a,e=np.radians(a),np.radians(e);return r*np.array([-np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
LT=dict(LED_N_near=LED["Nnear"],LED_N_far=LED["Nfar"],T_mirror=np.array([-40.29,-2.38,-87.03]),other_unit_N=np.array([-40.63,.62,-26.81]),other_unit_T=np.array([-88.38,-2.48,-24.12]),LED_T=LED["T"])
sh=lambda a,b:H2+(B[a][7:]+B[b][7:]-B["K2"][7:]-B["K3"][7:]).mean(0)/2
HO={"his hole K2-K3":H2,"hole K1-K2":sh("K1","K2"),"hole K3-N4":sh("K3","N4"),"hole N4-N5":sh("N4","N5")}
mir=lambda P:P*[-1,1]+[2*P[:,0].mean(),0]
G={(a,e):dirv(a,e) for a in range(-80,91,10) for e in range(-30,81,10)};R={}
for n,h in HO.items():
    print(n);print("  physical:",{l:(round(float(q[0]),1),q[1].round(1).tolist()) for l,q in ((l,fit(L,h,P)) for l,L in LT.items())})
    g=sorted(((round(float(q[0]),1),l,q[1].round(1).tolist()) for l,q in ((l,fit(L,h,P)) for l,L in G.items())),key=lambda t:t[0]);print("  any light:",g[:4],"| directions under 8 px:",sum(q[0]<8 for q in g));gm=min(fit(L,h,mir(P))[0] for L in G.values());print("  mirrored patch, best any light %.1f"%gm,flush=True)
