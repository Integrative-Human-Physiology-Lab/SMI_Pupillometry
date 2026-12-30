import numpy as np,cv2,pickle
P=pickle.load(open("clump_stacks.pkl","rb"));Z=P["Z"];O=P["out"]
def g(n):
    m=np.nan_to_num(O[n][0]).astype(np.float32);return cv2.cvtColor((np.clip((m+.55)/.85,0,1)*255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
def lab(im,t,at,to,c):
    a=tuple(int(v*Z) for v in at);b=tuple(int(v*Z) for v in to);cv2.line(im,a,b,c,2,16);cv2.circle(im,b,6,c,-1,16);cv2.circle(im,a,27,(20,20,20),-1,16);cv2.circle(im,a,27,c,3,16);w=cv2.getTextSize(t,0,1.2,3)[0];cv2.putText(im,t,(a[0]-w[0]//2,a[1]+w[1]//2),0,1.2,c,3,16)
Y=(60,216,255);C=(255,230,120)
a=g("clip1 before blink");lab(a,"X",(262,128),(243,143),Y)
b=g("clip3 lid higher")
for t,at,to in(("1",(118,205),(141,170)),("2",(182,222),(177,160)),("3",(150,100),(181,96)),("4",(228,70),(216,95)),("5",(300,95),(273,116)),("A",(290,14),(275,35))):lab(b,t,at,to,C)
def bar(t):
    s=np.full((64,a.shape[1],3),24,np.uint8);cv2.putText(s,t,(16,43),0,1.0,(255,255,255),2,16);return s
cv2.imwrite("ask_lashX.png",np.vstack([bar("Lid lower: this is lash X"),a,bar("Lid higher: which one is lash X?"),b]))
