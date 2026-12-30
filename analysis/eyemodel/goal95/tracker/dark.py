"""darkness across a line (sides minus middle, grey levels, best place within 5 px) at every seen frame, median: lash against eyeball line. labels by eye fixed beforehand. control: same line pushed 14 px sideways"""
import os,sys;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from parts import *
import pickle,cv2,json
from scipy.ndimage import map_coordinates as MC
T_=S.K.G95+"tracker/";I=pickle.load(open(T_+"inventory.pkl","rb"));TT=I["TT"];G=sorted([dict(map(tuple,g)) for g in I["G"] if len(g)>=3],key=lambda g:-len(g));E=json.load(open(T_+"eye_labels.json"));IM={}
def im(f):
    if f not in IM:IM[f]=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1)
    return IM[f]
def dk(f,q,push=0):
    q=rt.res(np.asarray(q,float),24);d=rt.dirs(q);n=np.c_[-d[:,1],d[:,0]];w=np.arange(-12,13)+push;P=q[:,None]+w[None,:,None]*n[:,None];p=MC(im(f),[P[...,1],P[...,0]],order=1,mode="nearest").mean(0);return max(min(p[k-6:k-3].mean(),p[k+4:k+7].mean())-p[k-1:k+2].mean() for k in range(7,18))
R=[]
for i,g in enumerate(G):
    v=[(dk(f,t["h"][f]),dk(f,t["h"][f],14)) for c,k in g.items() for t in TT[c] if t["id"]==k for f in t["seen"] if f in t["h"]];R.append(np.median(v,0))
R=np.array(R);b=np.array([i+1 in E["eyeball"] for i in range(len(R))]);e=np.array([i+1 in E["lid_edge"] for i in range(len(R))]);l=~b&~e
print("darkness, grey levels: lash quartiles",np.percentile(R[l,0],[5,25,50,75]).round(1),"| eyeball",R[b,0].round(1),"| lid edge",R[e,0].round(1),"| lash lines pushed aside",np.percentile(R[l,1],[25,50,75]).round(1))
print("lash darker than eyeball line in %.2f of pairs (%d x %d)"%((R[l,0][:,None]>R[b,0][None]).mean(),l.sum(),b.sum()))
for c in(1,2,3,4,6,8):print("cut at %d: eyeball removed %d of %d, lashes lost %d of %d"%(c,(R[b,0]<c).sum(),b.sum(),(R[l,0]<c).sum(),l.sum()))
