import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))];from feat import *
import views as V
from scipy.stats import rankdata
def auc(y,s):r=rankdata(s);n=y.sum();return (r[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
f=42716;B=[np.int32([[324,547],[302,580],[277,619]]),np.int32([[416,576],[410,600],[397,619],[374,640],[347,655]])];z=np.zeros((1080,960),np.uint8)
cv2.polylines(z,B,False,1,16);green=cv2.imread(D+f"v/irisnet/{f}.png").astype(int);gr=(green[...,1]-np.maximum(green[...,0],green[...,2]))>25;gr|=(green[...,1]-green[...,0]>5)&(green[...,1]-green[...,2]>40)
near=cv2.dilate(z,np.ones((25,25)))>0;S=(z>0)&(gr|(cv2.dilate(z,np.ones((1,1)))>0));y,x=np.mgrid[:1080,:960]
C=gr&~near&(x>360)&(x<620)&(y>470)&(y<680)
Bk=~gr&~near&(y>600)&(y<720)&(x>130)&(x<700);F,g,R=feats(f);S&=~g;C&=~g
print("px shadow",S.sum(),"clump",C.sum(),"clean eye",Bk.sum());print("direction (median) shadow",np.median(F["dirn"][S]),"clump",np.median(F["dirn"][C]),"| width",np.median(F["width"][S]),np.median(F["width"][C]))
r=[]
for k,v in F.items():r.append((auc(S[S|C],v[S|C]),auc(S[S|Bk],v[S|Bk]),"* "+k))
for k in V.KEYS:
    if k in("raw","irisnet","flow","sam","trails","shadownet"):continue
    a=V.make(k,f) if not os.path.exists(D+f"v/{k}/{f}.png") else cv2.imread(D+f"v/{k}/{f}.png",-1)
    if a is None:continue
    a=a.astype(float)
    if a.ndim==3:
        for i,c in enumerate("BGR"):r.append((auc(S[S|C],a[...,i][S|C]),auc(S[S|Bk],a[...,i][S|Bk]),k+" "+c))
    else:r.append((auc(S[S|C],a[S|C]),auc(S[S|Bk],a[S|Bk]),k))
for a,b,k in sorted(r,key=lambda t:-abs(t[0]-.5))[:26]:print("%-20s shadow vs clump %.2f | shadow vs clean eye %.2f"%(k,a,b))
