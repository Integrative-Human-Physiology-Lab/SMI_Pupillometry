# hide one lash in one frame, predict it from the single-bend model; against a flat move learned from the other lashes (better of the two nearest frames)
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
s=open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/arc.py").read().split('if __name__=="__main__":')[0];exec(s)
from multiprocessing import Pool
full={k:v for k,v in ob0.items()}
for a,b in zip(N7,K7):full[40,a]=rs(np.array(D40[b]),40)
def flat(f,g,h):
    A_=[(full[g,a],full[f,a]) for a in N7 if a!=h and (g,a) in full and (f,a) in full]
    if len(A_)<2 or (g,h) not in full:return np.nan
    c=np.vstack([p for p,_ in A_]).mean(0);d=np.vstack([q for _,q in A_]).mean(0)-c;mv=lambda m,q:q+m[:2]*10+((q-c)/100)@np.reshape(m[2:],(2,2)).T
    r=LS(lambda m:np.concatenate([d2c(q[::3],mv(m,p)).ravel() for p,q in A_]+[.5*m[2:]]),np.r_[d/10,0,0,0,0],loss="soft_l1",f_scale=3);return float(np.hypot(*d2c(full[f,h],mv(r.x,full[g,h])).T).mean())
def job(t):
    f,h=t;_,_,_,c,_,hid=fit(hide=(f,h),seeds=2);nb={8:(5,11),40:(5,11),15:(13,17)}[f];return f,h,hid,np.nanmin([flat(f,g,h) for g in nb])
if __name__=="__main__":
    J=[(40,h) for h in N7]+[(8,h) for h in N7]+[(15,h) for h in("66","71","72")];R=[]
    with Pool(3) as p:
        for r in p.imap_unordered(job,J):R.append(r);print("frame",r[0],"lash",r[1],"3D %.1f flat %.1f"%r[2:],flush=True)
    for f in(8,15,40):
        q=np.array([r[2:] for r in R if r[0]==f]);print("FRAME",f,"median 3D %.1f flat %.1f"%tuple(np.median(q,0)),"mean 3D %.1f flat %.1f"%tuple(q.mean(0)),"3D better in",int((q[:,0]<q[:,1]).sum()),"of",len(q))
    print("DONE")
