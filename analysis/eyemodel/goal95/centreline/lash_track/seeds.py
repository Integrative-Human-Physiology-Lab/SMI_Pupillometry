from com import *
S={(0,50009):{1:[(1288,572),(1296,600),(1304,625),(1313,649)],2:[(1334,556),(1346,588),(1360,612),(1376,634),(1394,652)],3:[(1444,645),(1452,664),(1463,684),(1475,703),(1490,716),(1518,728)],4:[(1450,582),(1466,604),(1478,628),(1490,652),(1504,672),(1520,690)]}}
def even(p,n):
    p=np.array(p,float);s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];q=np.linspace(0,s[-1],n);return np.stack([np.interp(q,s,p[:,k]) for k in(0,1)],1)
def snap(h,p,w=5,lam=.25,it=2):   # move a line sideways onto the dark ridge, stiffly
    R=ridge(h);R=R/np.quantile(R,.99);p=even(p,24)
    for _ in range(it):
        t=np.gradient(p,axis=0);t/=np.linalg.norm(t,axis=1)[:,None];n=np.stack([-t[:,1],t[:,0]],1);o=np.arange(-w,w+.1,.5);q=p[:,None]+o[None,:,None]*n[:,None];c=-cv2.remap(R.astype(np.float32),q[...,0].astype(np.float32),q[...,1].astype(np.float32),1)+.004*o**2
        D=c[0].copy();B=[];E=lam*(o[:,None]-o[None])**2
        for i in range(1,len(p)):T=D[None]+E;b=T.argmin(1);B.append(b);D=T.min(1)+c[i]
        k=[D.argmin()]
        for b in B[::-1]:k.append(b[k[-1]])
        d=o[np.array(k[::-1])];d=np.convolve(np.pad(d,3,mode="edge"),np.ones(7)/7,"valid");p=p+d[:,None]*n
    return p
if __name__=="__main__":
    Z=np.load("hp.npz");T=json.load(open("../phone_map/tracks.json"));P=json.load(open("../../physics/data/partly.json"));LN=["K1","K2","K3","N4","N5"]
    S[(0,50009)][5]=[(x+235,y) for x,y in P["50009"]["N5"]]
    for g,c in((42616,1),(42955,2)):S[(c,g)]={i+1:[(x+235,y) for x,y in P[str(g)][k]] for i,k in enumerate(LN)}
    out={};R=[]
    for (c,f),q in S.items():
        o=np.array([X0,CL[c][2]]);h=Z[str(c)][f-CL[c][0]].astype(np.float32);im=raw(c)[f-CL[c][0]];y1=int(min(p[1] for l in q.values() for p in l)-o[1])-40;y1=max(0,y1);g=cv2.createCLAHE(2.5,(8,8)).apply(np.minimum(im,190))[y1:y1+230,140:540];a=cv2.cvtColor(cv2.resize(g,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
        for l,p in q.items():
            p=snap(h,np.array(p,float)-o,w=4 if c==0 else 5);out[f"{c}|{f}|{l}"]=(even(p,5)+o).round(2).tolist()
            cv2.polylines(b,[((p-[140,y1]+.5)*4).astype(int)],False,[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)][l-1],1,16)
        R.append(np.hstack([a,b]))
    json.dump(out,open("seeds.json","w"));cv2.imwrite("seeds.png",cv2.resize(np.vstack(R),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA))
