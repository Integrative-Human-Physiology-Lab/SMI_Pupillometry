import os,sys; os.environ["CL_CPU"]="1"
import numpy as np, cv2
sys.path.insert(0,r"D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools/code")
from c1data import C1
D=C1(); Y=D.YC0; print("Y",Y,{k:len(v) for k,v in D.sets.items()}); tr=D.sets["closed_train"]; he=D.sets["closed_held"][::3]
print(tr); print(he)
S=[]; M=[]
for g in sorted(set(tr+he)): im=D.frame(g); S.append(im[Y:]); M.append(D.mask_closed(im))
np.savez("frames.npz",g=np.array(sorted(set(tr+he))),I=np.array(S,np.float32),M=np.array(M),Y=Y,tr=tr,he=he,held_all=D.sets["closed_held"],creep=D.sets["creep_held"])
G=sorted(set(tr+he)); i=G.index(62702); 
a=S[i].copy(); b=cv2.cvtColor(np.clip(a*1.5,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR); c,_=cv2.findContours(M[i].astype(np.uint8),0,2); cv2.drawContours(b,c,-1,(0,0,255),1); cv2.imwrite("look_mask.png",b)
print(a.shape,[m.sum() for m in M])
