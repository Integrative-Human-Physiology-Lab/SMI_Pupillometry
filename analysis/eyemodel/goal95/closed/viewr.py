import numpy as np,cv2,sys
R=np.load(sys.argv[1]); x0,x1,y0,y1=map(int,sys.argv[2].split(",")); a=np.hstack([R[k][y0:y1,x0:x1] for k in (0,1)]); a=cv2.resize(np.clip(128+a*float(sys.argv[3])*100,0,255).astype(np.uint8),None,fx=3,fy=3); cv2.imwrite(sys.argv[4],a)
