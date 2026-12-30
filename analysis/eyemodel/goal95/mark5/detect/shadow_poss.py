# shadow of K and T on the eye for each fitted arrangement: 3D lines (depth from the fit) -> 12 mm eye. Lights: the goggle lamps (geom.json) and the effective light of light_model/RESULTS.md (az -5, el +11; a proxy, not a lamp).
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect"]
from same_hair import lift,proj
from lineup import rs
import numpy as np
G=json.load(open("geom.json"));T=np.array(G["T"][1]);LM={k:np.array(v) for k,v in G["L"].items()}
def Ld(az,el):a,e=np.radians(az),np.radians(el);return np.array([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)])
def cast(X,light):       # light = lamp position, or a direction towards the light
    L=(light-X) if np.linalg.norm(light)>5 else np.tile(light,(len(X),1));L=L/np.linalg.norm(L,axis=1)[:,None];d=X-T;b=(d*L).sum(1);q=b*b-((d**2).sum(1)-144);t=b-np.sqrt(np.where(q>0,q,np.nan));return X-np.where(t>0,t,np.nan)[:,None]*L
LI={**LM,"effective":Ld(-5,11)}
if __name__=="__main__":
    for h in json.load(open("detect/runk.json"))[:4]:
        x=h["lines"]["42644"];print(h["h"]["k"],h["h"]["tip"],"T front" if h["h"]["front"][0] else "T behind")
        for i,(k,q) in enumerate(x.items()):
            c=rs(np.array(q)-[900,0],60);z=h["z"][i];u=np.linspace(0,1,60);X=lift(c,z[0]*(1-u)+z[1]*u);H=np.linalg.norm(X-T,axis=1)-12
            print("  %-3s height over the eye %.1f to %.1f mm;"%(k,H[0],H[-1]),{n:(lambda p:None if not np.isfinite(p).all(1).any() else [np.nanmin(p,0).round().astype(int).tolist(),np.nanmax(p,0).round().astype(int).tolist()])(proj(cast(X,l))) for n,l in LI.items()})
