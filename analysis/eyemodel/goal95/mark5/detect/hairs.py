# Whole hairs A,B,C (K) and 18,?,19 (T) from the pieces of the line graph; every end the data shows is an option:
#  0 stops where it meets the band | 1 runs along the band to K's tip | 2 half way down the lower line | 3 to the end of the lower line.  19: 0 stops at K, 1 where it fades, 2 to the glint/last trace.
import sys,json;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/toolbox"]
from place import *
from lash5 import prof,mc
from scipy.ndimage import gaussian_filter1d as gf
GJ=json.load(open("detect/graph.json"))
PC={"42617":dict(A=([5,12,28],[40,42,45]),B=([15,37],[40,42,45]),C=([20,33],[42,45]),D=([17,32],[45]),E=([30,39],[]),F=[36],low=[46,47],lowE=[47],tip=[(598,618),(614,617),(630,615)],Fx=(733,705)),
"42623":dict(A=([4,25],[29,38,41,42]),B=([7,19,20],[29,38,41,42]),C=([17,26],[33,41,42]),D=([23,27],[42]),E=([21,31],[]),F=[37,45],low=[43],lowE=[43],tip=[39,35,28],E19=[21,30,40,45],Fx=None),
"42648":dict(A=([7,25],[31,32]),B=([11,18],[31,32]),C=([20],[32]),D=([15],[]),E=([24],[]),F=[12],low=[33],lowE=[33],tip=[(745,765),(757,763)],Fx=(757,748))}
def chain(ref,ids,q=None):
    for i in ids:
        p=np.array([i],float) if isinstance(i,tuple) else np.array(GJ[ref]["s"][i]["p"])
        if q is None:
            if len(ids)>1 and not isinstance(ids[1],tuple):
                n=np.array(GJ[ref]["s"][ids[1]]["p"]);e=lambda z:min(np.hypot(*(z-n[0])),np.hypot(*(z-n[-1])));p=p[::-1] if e(p[0])<e(p[-1]) else p
            q=p;continue
        if len(p)>1:
            if np.hypot(*(p[-1]-q[-1]))<np.hypot(*(p[0]-q[-1])):p=p[::-1]
            m=np.hypot(*(p-q[-1]).T)>5;p=p[m] if m.sum()>3 else p
            if len(q)>12:q=q[:-3]                                            # take the hook of the skeleton out of the joint
        q=np.vstack([q,p])
    return q
def smooth(q,s=7):
    L=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];u=np.linspace(0,L[-1],max(int(L[-1]/2),12));z=np.c_[np.interp(u,L,q[:,0]),np.interp(u,L,q[:,1])];a=2*z[0]-z[1:40][::-1];b=2*z[-1]-z[-40:-1][::-1];n=len(a);w=gf(np.vstack([a,z,b]),s,axis=0);return w[n:n+len(z)]
def variants(ref):
    P=PC[ref];o={}
    for h in "ABCDE":
        own,band=P[h];low=P["lowE"] if h=="E" else P["low"];q=chain(ref,own);hook=q
        if h=="E" and ref=="42648":q=q[:int(np.argmax(q[:,0]>728))]      # the piece turns into K's tip at its end; the hair itself does not
        full=chain(ref,band+low,q);l0=len(chain(ref,band,q)) if band else len(q);k=l0+(len(full)-l0)//2
        o[h]=[smooth(q),smooth(hook if h=="E" and ref=="42648" else chain(ref,band+P["tip"],q)),smooth(full[:k]),smooth(full)]
    if "E19" in P:o["E"].append(smooth(chain(ref,P["E19"])))
    f=chain(ref,P["F"]);t=GJ[ref];top=min(o["E"][0][-1][1],f[-1][1]);j=max(int(.34*len(f)),6);o["F"]=[smooth(f[:j]),smooth(f),smooth(np.vstack([f,[P["Fx"]]])) if P["Fx"] else smooth(f)];return o
FRM={"42617":range(42612,42620),"42623":range(42620,42627),"42648":range(42636,42651)}
def con(G,q,d=6):v,_=prof(G,q,np.array([-d-1,-d,-d+1,-1,0,1,d-1,d,d+1.]));return 100*(1-v[:,3:6].mean(1)/np.minimum(v[:,:3].mean(1),v[:,6:].mean(1)))
if __name__=="__main__":
    OUT={};W=[];SH={"42617":["42613","42615","42619"],"42623":["42621","42624","42626"],"42648":["42636","42642","42649"]};CO=dict(A=(80,225,255),B=(60,170,255),C=(90,255,200),D=(255,170,90),E=(217,122,255),F=(120,255,120))
    for ref in PC:
        V=variants(ref);A=AVG[ref][0].astype(np.float32);sA=cv2.GaussianBlur(A,(0,0),1);MM=AVG[ref][1];print(int(ref)-42608,{h:["%d px %.1f%%"%(np.hypot(*np.diff(q,axis=0).T).sum(),con(sA,q).mean()) for q in v] for h,v in V.items()})
        for f in map(str,FRM[ref]):
            if f in MM:g=lambda q,M=MM[f]:ap(M,q)
            else:j=min(MM,key=lambda x:abs(int(x)-int(f)));u=aff(car[j],car[f]);g=lambda q,M=MM[j],u=u:u(ap(M,q))
            G=cv2.GaussianBlur(np.minimum(cv2.imread(f"f/{f}.png",0),150).astype(np.float32),(0,0),1.2);Z={h:[g(q) for q in v] for h,v in V.items()};al=[Z[h][3 if h!="F" else 1][::3] for h in "ABCDEF"];best=(-9,0,0)
            for dx in range(-7,8):
                for dy in range(-7,8):
                    s=np.mean([np.nan_to_num(con(G,q+[dx,dy]),nan=-5).clip(-5,12).mean() for q in al])-.04*np.hypot(dx,dy)
                    if s>best[0]:best=(s,dx,dy)
            if max(abs(best[1]),abs(best[2]))>=6:best=(best[0],0,0)      # at the edge of the search = not found, keep the measured motion
            OUT[f]={h:[(rs(q+[best[1],best[2]],48)[(rs(q,48)[:,0]+best[1])<786]+[900,0]).round(1).tolist() for q in v] for h,v in Z.items()};c0=np.mean([con(G,q).clip(-5,12).mean() for q in al])
            low=np.array(OUT[f]["D"][3])[30:]-[900,0];print("  %d: contrast %.1f%% -> %.1f%% with shift (%d,%d); lower line %.1f%%"%(int(f)-42608,c0,best[0],best[1],best[2],con(G,low).mean() if len(low)>3 else np.nan))
            if f in SH[ref]:
                y=int(np.array(OUT[f]["E"][0])[:,1].mean());x0,x1,y0,y1=410,790,max(y-150,0),y+215;a=cv2.createCLAHE(3,(8,8)).apply(np.minimum(cv2.imread(f"f/{f}.png",0),170))[y0:y1,x0:x1];a=cv2.resize(cv2.cvtColor(a,8),None,fx=1.8,fy=1.8);d=a.copy()
                for h in "ABCDEF":q=(np.array(OUT[f][h][-1 if h=="F" else 3])-[900+x0,y0])*1.8;cv2.polylines(d,[(q*16).astype(int)],False,CO[h],1,16,4)
                q=(np.array(OUT[f]["B"][1])-[900+x0,y0])*1.8;cv2.polylines(d,[(q*16).astype(int)],False,(255,255,255),1,16,4);cv2.putText(d,str(int(f)-42608),(5,28),0,.9,(255,255,255),2);t=np.hstack([a,d]);W.append(np.pad(t,((0,657-min(657,len(t))),(0,0),(0,0)))[:657])
    json.dump(OUT,open("detect/hairs.json","w"));cv2.imwrite("nets/chk.png",np.vstack([np.hstack(W[i:i+3]) for i in(0,3,6)]))
