import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
from xjunc import *
from collections import Counter
for f in(50006,42616,42716,42954,63460):
    g=pic(f);n=cv2.imread(f"v/lashnet2/{f}.png",0)[:,:787];dk=cv2.GaussianBlur(g,(0,0),8)-g;pk=dk>=cv2.dilate(dk,np.ones((7,7)))-1e-6;loc=pk&(n>60)&(dk>.1);loc[700:]=False;loc[:25]=False;loc[:,:25]=loc[:,-25:]=False;C=Counter()
    for y,x in zip(*np.nonzero(loc)):
        v,_=arms(g,x,y);thr=np.median(v);w=np.maximum(v[:18],v[18:]);o=[]
        for i in np.argsort(w):
            if w[i]>thr-.06:break
            if w[i]<=min(w[(i-1)%18],w[(i+1)%18]) and all(min(abs(i-j),18-abs(i-j))>=3 for j in o):o.append(i)
        C["lines through: %d"%min(len(o),3)]+=1
        if len(o)>=2:
            i,j=sorted(o[:2]);m1=(i+j)/2;q=[int(round(m1+k*9))%36 for k in range(4)];C["gaps open" if min(v[q])>=max(w[i],w[j])+.05 else "gaps not open"]+=1
    print(f,"dark peaks",int(pk.sum()),"on lash",int(loc.sum()),dict(C))
