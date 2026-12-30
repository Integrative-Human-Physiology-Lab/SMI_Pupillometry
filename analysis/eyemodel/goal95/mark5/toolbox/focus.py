"""FOCUS and OCCLUSION for followed lashes, with the project's camera model (montecarlo_v2/mc2_render: focus 73 mm, aperture 3.2 mm, F 4764 px, camera blur 1.1 px, grey = 14 + 241 Y^0.45).
width(img, line): width (sigma, px) and depth of the dark line at points along it; to_depth(sigma): the two distances (nearer / farther than focus) that would blur a hair of given thickness that much."""
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from lineup import *
from scipy.optimize import least_squares as LS
FOCUS,APER,F_,SIG0=73.,3.2,4764.1,1.1
Yl=lambda g:np.clip((g-14)/241,1e-4,1)**(1/.45)
def width(img,q,n=12,L=9,win=4):       # q raw px; profile across the line, averaged over +-win px along it; Gaussian dip on a sloping background, light in linear units
    q=rs(q,200)-[900,0];t=np.gradient(q,axis=0);t/=np.hypot(*t.T)[:,None];m=np.c_[-t[:,1],t[:,0]];Y=np.log(Yl(img)).astype(np.float32);u=np.arange(-L,L+.1,.5);step=np.hypot(*(q[1]-q[0]));w=max(1,int(win/step));o=[]
    for i in np.linspace(w,199-w,n).astype(int):
        P=np.array([q[j]+u[:,None]*m[j] for j in range(i-w,i+w+1)]);p=cv2.remap(Y,P[...,0].astype(np.float32),P[...,1].astype(np.float32),1).mean(0)
        r=min((LS(lambda z:z[0]+z[1]*u/10-z[2]*np.exp(-(u-z[3])**2/2/z[4]**2)-p,[p.max(),0,.3,0,s],bounds=([-9,-5,0,-4,.8],[2,5,5,4,8]),loss="soft_l1",f_scale=.03) for s in(1.5,3.,5.)),key=lambda r:r.cost)
        o.append([*(q[i]),r.x[4],r.x[2],float(np.sqrt(np.mean(r.fun**2)))])
    return np.array(o)
def to_depth(sig,thick=.08,pxmm=68.9):   # thick = hair diameter in mm
    e=np.sqrt(max(sig**2-SIG0**2-(thick*pxmm)**2/12,0));k=4*e/(APER*F_);return e,1/(1/FOCUS+k),1/(1/FOCUS-k)
