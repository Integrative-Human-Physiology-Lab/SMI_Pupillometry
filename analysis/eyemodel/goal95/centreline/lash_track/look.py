import numpy as np,cv2,json
Z=np.load("../phone_map/full.npz");T=json.load(open("../phone_map/tracks.json"));cl=cv2.createCLAHE(2.5,(8,8));R=[]
print({k:(Z[k].shape) for k in Z.files})
for f in(49997,50008,50016):
    im=cl.apply(np.clip(np.minimum(Z["49993"][f-49993].astype(float),190)-15,0,175).astype(np.uint8));x0,y0=1180,500;a=cv2.cvtColor(cv2.resize(im[y0:y0+260,x0:x0+400],None,fx=3.2,fy=3.2,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
    for l,c in zip(["K1","K2","K3","N4","N5"],[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]):cv2.polylines(b,[((np.array(T["b"][str(f)][l])-[x0,y0]+.5)*3.2).astype(int)],False,c,2,16)
    R.append(np.hstack([a,b]))
cv2.imwrite("../lash_track/look.png",np.vstack(R))
