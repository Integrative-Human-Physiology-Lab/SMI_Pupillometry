import sys, cv2, numpy as np
# faithful re-impl of find_pupil.rank_p_filter (no imshow so it runs headless)
def rank_p_filter(imgray, length=13, rank=2):
    out=imgray.copy(); mid=(length-1)//2; h,w=imgray.shape
    for i in range(h):
        for j in range(mid,w-mid):
            win=imgray[i,j-mid:j+mid+1]
            u=np.unique(win)
            if u.size>=rank: out[i,j]=u[u.size-rank]
    return out
VID=sys.argv[1]; OUT=sys.argv[2]
cap=cv2.VideoCapture(VID); i=0; g=None
while True:
    if not cap.grab(): break
    if i==270:
        ok,fr=cap.retrieve(); g=cv2.cvtColor(fr,cv2.COLOR_BGR2GRAY); break
    i+=1
cap.release()
# lash-heavy crop: upper-left where lashes cross the pupil top
crop=g[150:470, 430:900]
filt=rank_p_filter(crop,13,2)
combo=np.vstack([crop, np.full((6,crop.shape[1]),255,np.uint8), filt])
cv2.imwrite(f"{OUT}/lash_before_after_270.png",combo)
print("saved lash_before_after_270.png  (top=raw, bottom=after your rank-p lash filter)")
