import pickle,numpy as np,cv2
from scipy import ndimage as nd
from skimage.morphology import skeletonize,remove_small_objects
from skimage.filters import apply_hysteresis_threshold as hy
P=pickle.load(open("clump_stacks.pkl","rb"));Z=P["Z"];O=P["out"];N=list(O)
def seg(m):
    m=np.nan_to_num(m).astype(np.float32);m=np.minimum(m,.25);g=cv2.GaussianBlur(m,(0,0),1.0*Z/2)
    e=lambda r:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r*Z+1,)*2)
    t=cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_CLOSE,e(9)),(0,0),4*Z)-g      # darker than the gaps within 9 px
    k=remove_small_objects(hy(t,.07,.13),40*Z*Z);sk=skeletonize(k);return t,k,remove_small_objects(sk,12*Z,connectivity=2)
S={n:seg(O[n][0]) for n in N}
H,W=S[N[0]][1].shape;roi=np.zeros((H,W),bool);roi[25*Z:215*Z,30*Z:330*Z]=1
def cmp(a,b):
    A,B=S[a],S[b];best=None
    f=lambda sh:nd.shift(B[1].astype(np.float32),sh,order=0)>.5
    iou=(A[1]&B[1]&roi).sum()/((A[1]|B[1])&roi).sum()
    da,db=nd.distance_transform_edt(~A[2])/Z,nd.distance_transform_edt(~B[2])/Z
    x=np.r_[db[A[2]&roi],da[B[2]&roi]]
    c=[]   # chance: same shape shifted sideways 8-30 px
    for s in(-30,-22,-15,-9,9,15,22,30):
        q=np.roll(B[2],s*Z,1);dq=nd.distance_transform_edt(~q)/Z;y=np.r_[dq[A[2]&roi],da[q&roi]];c.append((np.median(y),(y<2).mean()))
    print("%-18s vs %-18s overlap %.2f | centreline median %.2f px, within 2 px %.0f%% | shifted copies: %.2f px, %.0f%%"%(a,b,iou,np.median(x),100*(x<2).mean(),*(np.mean(c,0)*[1,100])))
for i in range(5):
    for j in range(i+1,5):cmp(N[i],N[j])
R=[]
for n in N:
    a=cv2.cvtColor((np.clip((np.nan_to_num(O[n][0])+.6),0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR);b=a.copy();b[S[n][1]]=(.45*b[S[n][1]]+.55*np.array([60,190,255])).astype(np.uint8)
    c=a*0+25;c[S[n][1]]=(210,210,210)
    c[nd.binary_dilation(S[n][2],iterations=1)]=(40,40,230)
    for q,t in((a,n),(b,"clump shape"),(c,"shape + centrelines")):cv2.putText(q,t,(10,34),0,1,(80,255,255),2)
    R.append(np.hstack([a,b,c]))
cv2.imwrite("clump_shape.png",cv2.resize(np.vstack(R),None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA));pickle.dump(S,open("clump_shape.pkl","wb"))
