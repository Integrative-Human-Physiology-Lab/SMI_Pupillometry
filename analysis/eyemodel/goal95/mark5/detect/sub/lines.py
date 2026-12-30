# all kept lash lines refined to sub-pixel -> sub/detect/fan_data.pkl (same layout), widths/contrast/error bars in sub/detect/fan_width.pkl. points with a poor error bar are bridged from good neighbours
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))+"/detect"]
import pickle,numpy as np,cv2;from multiprocessing import Pool;from subpix import refine
def one(a):
    f,L=a;cv2.setNumThreads(1);g=cv2.GaussianBlur(np.minimum(cv2.medianBlur(cv2.imread(f"f/{f}.png",0)[:,:787],3),190).astype(np.float32),(0,0),.7);o=[]
    for c,k,p in L:
        q,m,s,d,sd=refine(g,p);bad=(sd>.35)|(abs(m)>3.5)|(d<2)
        if (~bad).sum()<max(6,.5*len(p)):continue
        i=np.arange(len(p));m2=np.interp(i,i[~bad],m[~bad]);from subpix import normals;o.append((c,k,f,p+m2[:,None]*normals(p),s,d,np.where(bad,9.,sd)))
    return o
if __name__=="__main__":
    W=pickle.load(open("detect/fan_data.pkl","rb"));by={}
    for c,V in W.items():
        for k,v in V.items():
            for f,p in v.items():by.setdefault(f,[]).append((c,k,p if p[0,1]<=p[-1,1] else p[::-1]))
    with Pool(3) as P:R=P.map(one,sorted(by.items()),chunksize=2)
    O={c:{} for c in W};B={c:{} for c in W};mv=[]
    for r in R:
        for c,k,f,p,s,d,sd in r:O[c].setdefault(k,{})[f]=p;B[c].setdefault(k,{})[f]=(s,d,sd)
    for c in O:
        O[c]={k:v for k,v in O[c].items() if len(v)>=.5*len({f for u in W[c].values() for f in u})};print("clip",c+1,"lines",len(W[c]),"->",len(O[c]),"pictures",sum(map(len,W[c].values())),"->",sum(map(len,O[c].values())),"| median own error %.3f px, width sigma %.2f px"%(np.median(np.concatenate([x[2] for k in O[c] for x in B[c][k].values()])),np.median(np.concatenate([x[0] for k in O[c] for x in B[c][k].values()]))))
    pickle.dump(O,open("sub/detect/fan_data.pkl","wb"));pickle.dump(B,open("sub/detect/fan_width.pkl","wb"))
