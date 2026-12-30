# One picture of the light search (lights4): shadows of the best light on both lid positions, and the miss for every light direction, real against mirrored stripes
import sys;sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect")
import lights4 as L4,lights as Q
from lights4 import *
import matplotlib;matplotlib.use("Agg");import matplotlib.patheffects;import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment as lsa
Z=np.load("detect/lights4.npz");nm=dict(zip("ABCDEFHMN",("a","b","c","18","?","19","5","L long","L short")));AZ=np.arange(-85,86,5);EL=np.arange(-40,61,5)
def sv(r):c=np.minimum(r,15);a,b=lsa(c);return c[a,b].mean(),a,b
mp={k:np.array([sv(r)[0] for r in Z[k][:-3]]).reshape(len(AZ),len(EL)).T for k in("real","mirrored")};bi=int(np.argmin(mp["real"].T.ravel()));best=GR[bi];print("best",best,mp["real"].min(),"mirrored",mp["mirrored"].min())
r,h=L4.pairres(best);_,a,b=sv(r);L=Ld(*best[1]);v=np.linspace(0,1,60);B2=np.c_[np.clip(1-2*v,0,None),1-np.abs(2*v-1),np.clip(2*v-1,0,None)]
C=dict(zip("ABCDEFHMN",("#ffd34d","#ff9a3c","#c6f24e","#5ab0ff","#ff7ad9","#4be08a","#b9a2ff","#ff6b5e","#59e0e0")))
fig,ax=plt.subplots(2,2,figsize=(16,12.4),facecolor="white");
for k,(n,y0) in enumerate((("low",430),("high",335))):
    A=np.load(f"detect/stripe_{n}.npz")["A"];g=cv2.createCLAHE(3,(8,8)).apply((np.clip(A,0,175)/175*255).astype(np.uint8));x=ax[0,k];x.imshow(g,cmap="gray");x.set_xlim(285,740);x.set_ylim(y0+330,y0-20);x.axis("off");x.set_title("Eyelid %s: shadows from the best single light"%("lower (frames 6-11)" if n=="low" else "higher (frames 14-17)"),fontsize=14,loc="left")
    for i,j in zip(a,b):
        l=Q.LS[i];q=rs(Q.HR[FR[n]][l][3 if l!="F" else 1],60);t=cast(q,B2@h[i,j],L)-[900,0];q=q-[900,0];p=Q.ST[n][Q.SN[j]][0];x.plot(*q.T,color=C[l],lw=1.2,alpha=.9);x.plot(*t.T,color=C[l],lw=4,alpha=.75);x.plot(*p.T,"o",color="white",ms=4,mec="black",mew=.4);m=t[np.isfinite(t).all(1)];m=m[np.hypot(*(m-p[len(p)//2]).T).argmin()]
        x.annotate(nm[l],m,xytext=(6,0),textcoords="offset points",color=C[l],fontsize=13,fontweight="bold",path_effects=[matplotlib.patheffects.withStroke(linewidth=3,foreground="black")])
for k,(n,t) in enumerate((("real","The REAL stripes"),("mirrored","FAKE stripes (mirror image), the check"))):
    x=ax[1,k];im=x.imshow(mp[n],origin="lower",extent=[-87.5,87.5,-42.5,62.5],cmap="viridis",vmin=6,vmax=15,aspect="auto");j=np.unravel_index(mp[n].argmin(),mp[n].shape);x.contour(AZ,EL,mp[n],[mp[n].min()+.5],colors="white",linewidths=1.5)
    x.plot(AZ[j[1]],EL[j[0]],"*",ms=20,color="white",mec="black");x.annotate("best %.1f px"%mp[n].min(),(AZ[j[1]],EL[j[0]]),xytext=(14,12),textcoords="offset points",color="white",fontsize=13,fontweight="bold",path_effects=[matplotlib.patheffects.withStroke(linewidth=3,foreground="black")])
    for la,(p,q) in {"Lamp 1":(-42,2),"Lamp 2":(-46,1),"Lamp 3":(44,-3)}.items():x.plot(p,q,"o",ms=9,color="white",mec="black");x.annotate(la,(p,q),xytext=(0,-18 if la!="Lamp 2" else 10),textcoords="offset points",ha="left" if la=="Lamp 1" else "right" if la=="Lamp 2" else "center",color="white",fontsize=11,path_effects=[matplotlib.patheffects.withStroke(linewidth=2.5,foreground="black")])
    x.set_title(t,fontsize=14,loc="left");x.set_xlabel("light from the left  <-  degrees to the side  ->  light from the right",fontsize=12);x.set_ylabel("degrees up",fontsize=12);fig.colorbar(im,ax=x,label="average miss, px (dark = better)")
fig.tight_layout();fig.savefig("nets/light_search.png",dpi=100)
