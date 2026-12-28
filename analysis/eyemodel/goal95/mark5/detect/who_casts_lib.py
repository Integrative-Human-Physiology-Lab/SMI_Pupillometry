import numpy as np;import shadow_heights as SH
def dist(b,s):s=SH.rs(s,80);D=np.hypot(b[:,None,0]-s[None,:,0],b[:,None,1]-s[None,:,1]);return min(np.sqrt((D.min(1)[2:-2]**2).mean()),40.)
