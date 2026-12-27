# networks averaged on the same line-up as the picture -> detect/avgn_<ref>.npz (U ucs, L lashnet)
import numpy as np,cv2
for ref in("42617","42623","42648"):
    Z=np.load(f"detect/avg_{ref}.npz");o={}
    for n,k in(("ucs","U"),("lashnet","L")):
        o[k]=np.mean([cv2.warpAffine(cv2.imread(f"v/{n}/{f}.png",0).astype(np.float32),M.astype(np.float32),(960,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP) for f,M in zip(Z["F"],Z["M"])],0)
    np.savez_compressed(f"detect/avgn_{ref}.npz",**o)
