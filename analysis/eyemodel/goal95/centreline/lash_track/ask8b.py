exec(open("centreline/lash_track/ask8.py").read().split("np.save")[0])
import re;s=open("centreline/lash_track/band.py").read();print(re.findall(r".*BX.*",s)[:3])
R=[g("clip2 lid higher"),g("clip3 lid higher")]
for im in R:
    for t in range(0,380,40):cv2.putText(im,str(t),(t*Z,20),0,.6,(255,200,0),1)
    for t in range(0,260,40):cv2.putText(im,str(t),(0,t*Z+8),0,.6,(255,200,0),1)
cv2.imwrite("centreline/lash_track/ask8_dbg2.png",np.vstack(R))
