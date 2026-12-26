"""Lines on the clump-held-still stacks, one row per stretch: picture | lines | second set. usage: gc_clumpfig.py <out.png> <fmtA> [<fmtB>] ; fmt like Ksmk_{g}"""
from gc_metric import *
NAME=dict(b="clip1 before blink",a="clip1 after blink",c="clip2",d="clip3",e="clip5"); S=3; R=[]; pal=[(80,80,255),(80,255,80),(255,160,60),(60,230,255),(255,80,255),(255,255,80),(160,160,255),(120,255,200)]
for g in "bacde":
    I=np.load(OUT+f"stack_K{g}.npz")["mean"]; b=cv2.resize(cv2.cvtColor(np.clip((I-40)*1.7,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR),None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); row=[b.copy()]; cv2.putText(row[0],NAME[g],(8,24),0,.7,(80,255,255),2)
    for f in sys.argv[2:]:
        im=b.copy(); d=pickle.load(open(OUT+f"trace_{f.format(g=g)}.pkl","rb"))
        for i,(p,c) in enumerate(zip(d["P"],d["con"])):
            if np.median(c)>=4: cv2.polylines(im,[np.round((p+.5)*S*16).astype(np.int32)],False,pal[i%8],1,cv2.LINE_AA,4)
        row.append(im)
    R.append(np.hstack(row))
cv2.imwrite(OUT+"REVIEW/"+sys.argv[1],np.vstack(R))
