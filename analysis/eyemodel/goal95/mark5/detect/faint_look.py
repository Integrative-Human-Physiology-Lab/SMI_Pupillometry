# what faint shadows are there? white of the eye with lashes filled in, divided by its own smooth brightness, contrast x8; one frame vs 5 frames lined up on the lid
import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import numpy as np,cv2,lash_all as L
def fill(g,m,s=25):
    w=(~m).astype(np.float32);return cv2.GaussianBlur(g*w,(0,0),s)/np.maximum(cv2.GaussianBlur(w,(0,0),s),1e-3)
def rel(f,h):
    m=L.fld(f,h)
    if m is None:return None
    g=cv2.medianBlur(L.rd(f"f/{h}.png").astype(np.uint8),3).astype(np.float32);l=((L.rd(f"v/lashnet2/{h}.png")>50)|(L.rd(f"v/ucs/{h}.png")>50)|(g>170)|(g<30)).astype(np.uint8);l=cv2.dilate(l,np.ones((9,9)));return cv2.remap(g,m[0],m[1],1,borderMode=1),cv2.remap(l,m[0],m[1],0,borderValue=1)>0
def look(f,off):
    G=0;W=0
    for d in off:
        if L.CL.get(f+d)!=L.CL[f]:continue
        r=rel(f,f+d)
        if r is None:continue
        w=(~r[1]).astype(np.float32);G=G+r[0]*w;W=W+w
    bad=W<1;g=G/np.maximum(W,1);k=cv2.GaussianBlur((~bad).astype(np.float32),(0,0),1.5);g=cv2.GaussianBlur(np.where(bad,0,g),(0,0),1.5)/np.maximum(k,.05);bg=fill(g,bad,32);return np.where(bad,0,1-g/np.maximum(bg,1)),bad
if __name__=="__main__":
    T=[]
    for f in(50010,42613,42623,42709,42716,42721):
        g=np.clip((L.rd(f"f/{f}.png")-8)*1.7,0,255);h=[g]
        for off in((0,),(-2,-1,0,1,2)):r,b=look(f,off);o=np.clip(128-r*128*8,0,255);o[b]=60;h.append(o)
        T.append(np.hstack(h)[400:860])
    cv2.imwrite("nets/chk.png",cv2.resize(np.vstack(T).astype(np.uint8),None,fx=.62,fy=.62,interpolation=3))
