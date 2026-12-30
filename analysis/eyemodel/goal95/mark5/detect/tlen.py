# Trident to its REAL ends (Valentin's catch, frame 16): traced on the lined-up picture + lined-up networks, carried to every frame. Length is an option: short (stops at K) / half / full (as far as anything is seen).
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from place import *
from lash5 import sg
from skimage.graph import route_through_array
# way points (crop px) read off the averages; "x" = index of the point where the lash meets K (tail starts there)
WP={"42617":{"18":([(541,545),(560,580),(584,607),(600,620),(620,636),(650,667),(690,711),(718,740)],3),"?":([(572,530),(590,580),(612,605),(630,622),(639,648),(652,669),(690,711),(718,740)],3),"19":([(612,553),(640,598),(665,638),(700,677),(733,706),(752,724)],None)},
"42623":{"18":([(512,425),(530,462),(556,482),(580,518),(605,543),(650,585),(700,640),(727,662)],2),"?":([(555,410),(564,440),(576,468),(588,492),(598,528),(612,550),(650,585),(700,640),(727,662)],2),"19":([(590,455),(603,480),(620,515),(655,560),(688,594),(697,611)],None)},
"42648":{"18":([(580,620),(600,650),(640,702),(660,730),(692,755),(732,778),(778,814)],4),"?":([(600,597),(640,668),(680,712),(715,751),(733,775),(778,814)],3),"19":([(645,612),(690,672),(742,732),(757,748)],None)}}
def cost(ref):
    A=np.clip(AVG[ref][0],0,150);R_=0
    for s in(1.8,2.6):
        b=cv2.GaussianBlur(A,(0,0),s);xx=cv2.Sobel(b,5,2,0);yy=cv2.Sobel(b,5,0,2);xy=cv2.Sobel(b,5,1,1);R_=np.maximum(R_,s*s*((xx+yy)/2+np.sqrt(((xx-yy)/2)**2+xy**2)))
    N=np.load(f"detect/avgn_{ref}.npz");r=np.clip(R_/np.percentile(R_[350:800,450:780],97),0,1);return 1/(.05+.5*r+.3*N["U"]/255+.3*np.clip(N["L"]/160,0,1)),A
def trace(ref,W):
    C,A=cost(ref);o=[];ix=[]
    for a,b in zip(W[:-1],W[1:]):
        p,_=route_through_array(C,(int(a[1]),int(a[0])),(int(b[1]),int(b[0])),fully_connected=True,geometric=True);o+=[(x,y) for y,x in p][(1 if o else 0):];ix.append(len(o)-1)
    p=np.array(o,float);L=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];n=max(int(L[-1]/3),20);u=np.linspace(0,L[-1],n);q=np.c_[np.interp(u,L,p[:,0]),np.interp(u,L,p[:,1])];k=min(15,n//2*2-1);q=np.c_[sg(q[:,0],k,2),sg(q[:,1],k,2)]
    return q,[L[i]/L[-1] for i in ix]
def contrast(g,q,d=6):
    v,_=prof(g,q,np.array([-d-1,-d,-d+1,-1,0,1,d-1,d,d+1.]));return 100*(1-v[:,3:6].mean(1)/np.minimum(v[:,:3].mean(1),v[:,6:].mean(1)))
from lash5 import prof,mc
FR_={"42617":range(42612,42620),"42623":range(42620,42627),"42648":range(42636,42651)}
if __name__=="__main__":
    OUT={};W=[]
    for ref,WW in WP.items():
        MM=AVG[ref][1];Lr={};A=AVG[ref][0].astype(np.float32);sA=cv2.GaussianBlur(A,(0,0),1)
        for k,(w,x) in WW.items():
            q,fr=trace(ref,w);cr=fr[x-1] if x else .34;Lr[k]=(q,cr);t=contrast(sA,q);m=len(q);i=int(cr*m);h=(i+m)//2
            print(int(ref)-42608,k,"length %.0f px, K at %.0f; darker than both sides: to K %.1f %%, first half after K %.1f %%, last half %.1f %%"%(3*m,3*i,t[:i].mean(),t[i:h].mean(),t[h:].mean()))
        for f in map(str,FR_[ref]):
            if f in MM:g=lambda q,M=MM[f]:ap(M,q)
            else:j=min(MM,key=lambda x:abs(int(x)-int(f)));u=aff(car[j],car[f]);g=lambda q,M=MM[j],u=u:u(ap(M,q))
            G=cv2.GaussianBlur(cv2.imread(f"f/{f}.png",0).astype(np.float32),(0,0),1.2);OUT[f]={};s=[]
            for k,(q,cr) in Lr.items():
                z=g(q);c_=[]
                v,n=prof(G,z,np.arange(-12,12.1,1));i=int(cr*len(z));T_=v[i:]                    # small per-frame sideways correction of the tail, linear along it
                best=(-1e9,0,0)
                for a in range(-4,5):
                    for b in range(-7,8):
                        o=np.linspace(a,b,len(T_));r=np.arange(len(T_));cc=lambda e:mc(T_,[r,np.clip(o+e+12,0,24)],order=1);val=(np.minimum(cc(-6),cc(6))-cc(0)).clip(-8,12).mean()-.06*(abs(a)+abs(b))
                        if val>best[0]:best=(val,a,b)
                o=np.r_[np.linspace(0,best[1],i) if i else [],np.linspace(best[1],best[2],len(z)-i)];z=z+o[:,None]*n;ok=z[:,0]<786;z=z[:np.argmin(ok)] if not ok.all() else z
                OUT[f][k]=dict(p=(rs(z,60)+[900,0]).round(1).tolist(),x=round(min(i/len(z),.97),3));s.append("%s %.1f%% (%d,%d)"%(k,contrast(G,z)[i:].mean(),best[1],best[2]))
            print("  ",int(f)-42608,"tail:",", ".join(s))
    json.dump(OUT,open("detect/tlen.json","w"))
    for f in("42613","42616","42619","42621","42624","42626","42636","42642","42650"):
        y=int(np.array(OUT[f]["?"]["p"])[:,1].mean());x0,x1,y0,y1=500,790,max(y-140,0),y+175;a=cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),170))[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(a,8),None,fx=1.6,fy=1.6);d=a.copy()
        for k,c_ in(("18",(80,225,255)),("?",(217,122,255)),("19",(120,255,120))):q=(np.array(OUT[f][k]["p"])-[900+x0,y0])*1.6;cv2.polylines(d,[(q*16).astype(int)],False,c_,1,16,4)
        cv2.putText(d,str(int(f)-42608),(5,28),0,.9,(255,255,255),2);t=np.hstack([a,d]);W.append(np.pad(t,((0,504-min(t.shape[0],504)),(0,0),(0,0)))[:504])
    cv2.imwrite("nets/chk.png",np.vstack([np.hstack(W[i:i+3]) for i in(0,3,6)]))
