import numpy as np, cv2, sys
z=np.load(f"tmpl_{sys.argv[1]}.npz"); U=z["U"][0,48:-48]; B=z["B"][0,48:-48]
def n(a,s=8):
    h=a-cv2.GaussianBlur(a,(0,0),s); return np.clip(128+h*float(sys.argv[2])*100,0,255).astype(np.uint8)
f=np.load("frames.npz"); 
cv2.imwrite("view_tmpl.png",np.vstack([n(U),np.full((4,1451),255,np.uint8),n(B)])); print(z["z"].std(0))
