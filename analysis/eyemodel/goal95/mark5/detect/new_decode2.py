import cv2,os,json,numpy as np
S=json.load(open("detect/new2_starts.txt"));S.sort();os.makedirs("new2/f",exist_ok=True);want={f:k for k,a in enumerate(S) for f in range(a,a+42)};want[42612]=-1
json.dump([[k,f] for f,k in sorted(want.items()) if k>=0],open("new2/frames.json","w"));c=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4");i=0
while i<=max(want):
    if not c.grab():print("stopped at",i);break
    if i in want:
        g=cv2.cvtColor(c.retrieve()[1],6);o=np.zeros((1080,960),np.uint8);p=g[:,900:1860];o[:,:p.shape[1]]=p
        if want[i]==-1:a=cv2.imread("f/42612.png",0);print("check against the old picture of 42612: mean difference %.3f"%np.abs(a[:,:787].astype(float)-o[:,:787]).mean())
        else:cv2.imwrite(f"new2/f/{i}.png",o)
    i+=1
print("frames",len(os.listdir("new2/f")))
