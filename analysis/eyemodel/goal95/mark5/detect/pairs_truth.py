from c2cast import *
import sys
def synth(az,el,d,pts,hs,noise,seed=0):
    a,e=np.radians([az,el]);L=T_+d*np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)]);g["L"]["x"]=L.tolist();S=np.array([castH(np.array([p],float),np.array([h]),0,"x")[0] for p,h in zip(pts,hs)]);r=np.random.default_rng(seed);return S+r.normal(0,noise,S.shape)
P=[(399,468),(423,465),(470,471),(504,552),(452,488)];H=[2.2,2.0,2.4,3.4,2.6];S=synth(-42,7,90,P,H,1.5);print(S.round(1).tolist())
json.dump({f"pt{i}":dict(kind="pair",light=1,frame=42615,**{"from":[p[0]+899.5+.5,p[1]*1.0],"to":[float(s[0])+900,float(s[1])]},t=i) for i,(p,s) in enumerate(zip(P,S)) if np.isfinite(s).all()},open("_test/pairs.json","w"))
