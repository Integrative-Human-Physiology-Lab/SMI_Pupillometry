from gc_high import *
from gc_bezsearch import pts
def pan(im,x0,y0,w,h,S,Ls=(),ttl=""):
    b=cv2.resize(cv2.cvtColor(np.clip((im[y0:y0+h,x0:x0+w]-30)*1.5,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); pal=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80)]
    for n,P in Ls:
        q=(np.asarray(P)-[x0,y0]+.5)*S; k=pal[int(n)%6]; cv2.polylines(b,[np.round(q*16).astype(np.int32)],False,k,1,cv2.LINE_AA,4); cv2.putText(b,str(n),tuple(int(v) for v in q[len(q)//2]+[4,0]),0,.5,k,1,cv2.LINE_AA)
    cv2.putText(b,ttl,(6,20),0,.6,(80,255,255),2); return b
def lines(t,o,mc=4):
    d=pickle.load(open(OUT+f"trace_K{t}.pkl","rb")); return [(i,np.asarray(p)+o) for i,(p,c) in enumerate(zip(d["P"],d["con"])) if np.median(c)>=mc and len(p)>=15]
if __name__=="__main__":
    L=lines("L_l",[1290,400]); H_=lines("H_h",[HX,HY]); print(len(L),len(H_)); I=np.load(OUT+"stack_Kh.npz")["mean"]
    cv2.imwrite(OUT+"REVIEW/_hi.png",np.hstack([pan(I,0,30,394,290,3.2,ttl="42966"),pan(I,0,30,394,290,3.2,[(n,p-[HX,HY]) for n,p in H_])]))
    cv2.imwrite(OUT+"REVIEW/_lo.png",np.hstack([pan(raw(2,42955),1290,400,394,230,3.2,ttl="42955"),pan(raw(2,42955),1290,400,394,230,3.2,L)]))
    cv2.imwrite(OUT+"REVIEW/_jump.png",np.vstack([np.hstack([pan(raw(2,f),1290,y,394,220,3,ttl=str(f)) for f,y in r]) for r in (((42957,400),(42958,390)),((42959,345),(42960,335)))]))
