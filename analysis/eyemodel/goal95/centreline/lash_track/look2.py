import numpy as np,cv2,json
Z=np.load("../phone_map/full.npz");T=json.load(open("../phone_map/tracks.json"));R=[]
for c,n,f in(("49993","b",50009),("49993","b",49997),("42609","d",42616),("42943","e",42955)):
    h=T[n][str(f)];y0=int(min(q[0][1] for q in h.values()))-35;x0,z=1220,5
    im=np.clip((np.minimum(Z[c][f-int(c)].astype(float),130)-20)/110*255,0,255).astype(np.uint8)[y0:y0+190,x0:x0+300]
    a=cv2.cvtColor(cv2.resize(im,None,fx=z,fy=z,interpolation=cv2.INTER_CUBIC),cv2.COLOR_GRAY2BGR);b=a.copy()
    for l,k in zip(["K1","K2","K3","N4","N5"],[(94,224,94),(94,107,255),(255,184,92),(60,216,255),(240,124,255)]):
        for x,y in (np.array(h[l])-[x0,y0]+.5)*z:cv2.circle(b,(int(x),int(y)),5,k,-1,16)
    cv2.putText(a,str(f),(10,40),0,1.2,(0,255,255),3);R.append(np.hstack([a,b]))
cv2.imwrite("look2.png",cv2.resize(np.vstack(R),None,fx=.62,fy=.62,interpolation=cv2.INTER_AREA))
