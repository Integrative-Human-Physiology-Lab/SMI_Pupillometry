# depth curve per lash from ALL frames (movement only, shadows never used), tilt taken out, size 1
import sys,pickle,numpy as np
g={"__name__":"x"};sys.argv=["x",".7"];exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/a_lash_clean.py").read().split('\nif __name__=="__main__":')[0],g)
L=g["L"];XF,Bz=g["MODELS"]["plate (affine), depth"];al=np.arange(len(g["H"]));b=g["fitr"](al,XF,Bz,seeds=4)
Z=np.einsum("hpk,hk->hp",Bz,b[1]);W=np.c_[g["Q"].reshape(-1,2),np.ones(L*6)];co=np.linalg.lstsq(W,Z.ravel(),rcond=None)[0];Z=Z-(W@co).reshape(L,6);Z/=Z.std();out=[]
for i,c in enumerate(g["C"]):k=g["kk"][i];out.append(np.interp(np.arange(len(c)),k,Z[i]))
pickle.dump(dict(C=g["C"],Z=out),open("detect/lash_depth.pkl","wb"));print("lashes",L,"frames",len(al),"depth middle of each lash (size 1):",[round(float(z.mean()),1) for z in out])
