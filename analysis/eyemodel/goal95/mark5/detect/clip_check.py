# replace the odd-frame check: value = mean line evidence (picture ridge + both networks) of the ODD frames along the last part of the version. Control: the same versions shifted sideways 7-14 px.
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from clip_sweep import Q,L,np,cv2,rec
def evid(I):
    A,U,N,w=Q.mean(I);b=cv2.GaussianBlur(A,(0,0),14);F=np.clip(A/np.maximum(b,15)*100,0,150).astype(np.float32);m=(w>.5)&(A<150);n=lambda a:L.nrm(L.ridge(a.astype(np.float32)),m);return cv2.GaussianBlur((n(F)+n(150-np.clip(U,0,255)*150/255)+n(150-np.clip(N*1.2,0,255)*150/255))/3*m,(0,0),1.).astype(np.float32)
def val(E,q,k):p=q[-k:].astype(np.float32);return float(np.mean(cv2.remap(E,p[None,:,0],p[None,:,1],1)[0]))
def side(q,s):t=np.gradient(q,axis=0);return q+s*np.c_[-t[:,1],t[:,0]]/(np.hypot(*t.T)[:,None]+1e-6)
if __name__=="__main__":
    import inspect
    src=inspect.getsource(Q.build);assert "O.append(dict(root=root[0],q=q,c=k,ok=k>.01))" in src
    src=src.replace("O.append(dict(root=root[0],q=q,c=k,ok=k>.01))","O.append(dict(root=root[0],q=q,c=k,n=max(int(l/2),6)))").replace("    R={}\n","    return A,O\n    R={}\n",1);ns=dict(Q.__dict__);exec(src,ns);D=[]
    for c,s,I in Q.stretches():
        if c not in(1,4):continue
        A,O=ns["build"](I);E=evid(I[1::2])
        for o in O:o["e"]=val(E,o["q"],o["n"]);o["x"]=[val(E,side(o["q"],s_),o["n"]) for s_ in(-14,-10,-7,7,10,14)];o["cx"]=[float(np.mean(L.contrast(cv2.GaussianBlur(Q.mean(I[1::2])[0],(0,0),.8),side(o["q"],s_))[-o["n"]:])) for s_ in(-10,10)] if len(O)<0 else []
        D.append((c,I,O))
    for t in(.05,.08,.10,.13,.16,.20,.25,.30):
        w=[];z=[];kept=0;tot=0
        for c,I,O in D:
            R={};[R.setdefault(o["root"],[]).append(o["q"]) for o in O if o["e"]>t];r,k=rec([dict(all=v) for v in R.values()],I);w.append(100*r if r==r else np.mean(list(k.values())));z+=[x>t for o in O for x in o["x"]];kept+=sum(o["e"]>t for o in O);tot+=len(O)
        print("limit %.2f | known lashes found: clip 2 start %.0f %%, clip 2 end %.0f %%, clip 5 %.0f %% | versions kept %d of %d | shifted (wrong) lines that pass %.0f %%"%(t,*w,kept,tot,100*np.mean(z)))
