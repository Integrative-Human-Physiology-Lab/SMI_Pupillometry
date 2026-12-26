"""frames of the passages: raw window x 1100-1720, y 60-660 only, from the files already on disk -> pass_frames.npz (small)"""
from gc_tie import *
PG={"1818":(1818,1830),"56291":(56291,56296),"62399":(62399,62404),"56624":(56624,56632),"43398":(43398,43413),"43599":(43599,43601)}
if __name__=="__main__":
    D={}
    for n,(a,b) in PG.items():
        im=[slow(f) for f in range(a,b+1)]; w=im[0].shape[1]; ox=0 if w>1500 else 900; print(n,im[0].shape,[round(float(cv2.Laplacian(cv2.GaussianBlur(i,(0,0),1.2),cv2.CV_32F)[60:660,1250-ox:1686-ox].std()),2) for i in im]); D[n]=np.stack([np.pad(i,((0,0),(ox,0)))[60:660,1100:1720] if ox else i[60:660,1100:1720] for i in im]).astype(np.uint8)
    np.savez_compressed(OUT+"pass_frames.npz",**D)
    R=[]
    for n in D: 
        s=D[n]; t=[cv2.putText(cv2.resize(np.clip((s[i].astype(np.float32)-30)*1.4,0,255).astype(np.uint8),None,fx=1,fy=1),f"{PG[n][0]+i}",(5,590),0,.7,255,2) for i in (0,len(s)//2,len(s)-1)]; R.append(np.hstack(t))
    cv2.imwrite(OUT+"REVIEW/_pf.png",np.vstack([np.hstack(R[i:i+2]) for i in (0,2,4)]))
