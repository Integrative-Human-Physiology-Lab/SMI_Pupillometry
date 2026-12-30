# do the placed lashes sit on the dark hairs? darkness across each lash, sideways -12..12 px, in every frame; own best offset per lash per frame
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import pickle,numpy as np,cv2
from scipy.ndimage import map_coordinates
D=pickle.load(open("detect/strand_all.pkl","rb"));OUT=D["OUT"];C=D["C"];H=[h for h in sorted(OUT) if OUT[h]["corr"]>=.7];of=np.arange(-12,12.1,.5);P=np.zeros((len(H),len(C),len(of)))
cl=pickle.load(open("detect/strand_em.pkl","rb"))["clip"];
def prof(I,X):
    I=cv2.GaussianBlur(cv2.medianBlur(I,3).astype(np.float32),(0,0),1.);I=I-cv2.GaussianBlur(I,(0,0),14);o=[]
    for x in X:n=np.gradient(x,axis=0);n/=np.maximum(np.hypot(*n.T),1e-6)[:,None];n=np.c_[-n[:,1],n[:,0]];o.append([map_coordinates(I,[(x+d*n)[:,1],(x+d*n)[:,0]],order=1,mode="nearest").mean() for d in of])
    return np.array(o)
for a,h in enumerate(H):P[a]=prof(cv2.imread(("fresh2/" if h>=56000 else "fresh/")+f"{h}.png",0),OUT[h]["X"])
m=P.mean((0,1));print("all lashes, grey level against surroundings by sideways offset:",dict((float(o),round(float(v),1)) for o,v in zip(of[::4],m[::4])));near=np.abs(of)<=5;b=of[near][P[...,near].argmin(-1)];print("own darkest place within 5 px: median offset %.2f, mean size %.2f, within 1 px %.2f of lash-frames"%(np.median(b),np.abs(b).mean(),(np.abs(b)<=1).mean()))
print("per lash: steady offset px, darkness there, darkness on the line");M=P.mean(0)
for i in range(len(C)):j=np.nonzero(near)[0][M[i][near].argmin()];print("  %2d length %3d root (%d,%d): %+.1f | %.1f | %.1f"%(i,2*len(C[i]),*C[i][0],of[j],M[i][j],M[i][len(of)//2]))
F=D["G0"]["F"];Q=np.stack([prof(cv2.imread(f"f/{f}.png",0),[x[t] for x in cl["X"]]) for t,f in enumerate(F)]).mean(0);print("the same in clip 1: steady offset per lash",[float(of[np.nonzero(near)[0][q[near].argmin()]]) for q in Q])
