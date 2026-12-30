import sys;sys.path[:0]=[__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect",__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))]
import lid_means_fit as L,numpy as np,cv2
i=2;M=np.nan_to_num(L.M[L.FR[i]]["mean"]).clip(0,255).astype(np.uint8);a=cv2.cvtColor(cv2.createCLAHE(3,(8,8)).apply(M),cv2.COLOR_GRAY2BGR)[540:740,190:560];a=cv2.resize(a,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC);b=a.copy()
t=lambda x,y:(int((x/2)*4),int((y/2-120)*4))   # coordinates of clump_look.png, left picture
def lab(s,p,q,c):cv2.arrowedLine(b,t(*q),t(*p),(0,0,0),7,cv2.LINE_AA,tipLength=.12);cv2.arrowedLine(b,t(*q),t(*p),c,3,cv2.LINE_AA,tipLength=.12);x,y=t(*q);cv2.circle(b,(x,y),24,(0,0,0),-1);cv2.circle(b,(x,y),22,c,-1);cv2.putText(b,s,(x-11,y+11),0,1.,(0,0,0),3,cv2.LINE_AA)
O=(61,155,255);G=(120,230,120)
lab("A",(252,520),(170,560),O);lab("B",(362,510),(440,580),O);lab("C",(548,540),(640,600),O);lab("1",(500,462),(610,520),G);lab("2",(500,403),(640,380),G)
cv2.imwrite("nets/which_streaks.png",np.vstack([a,b]))
