import cv2,json,os
w={v[1] for d in("new","new2") for v in json.load(open(d+"/frames.json"))};os.makedirs("new_full",exist_ok=True);c=cv2.VideoCapture("C:/Komisaruk_Lab/Studies/Iris Study/iris/RAW/BN_070622/LEFT_BN_070622V0215_20780207_165810.mp4");i=0
while i<=max(w):
    if not c.grab():break
    if i in w:cv2.imwrite(f"new_full/{i}.png",cv2.cvtColor(c.retrieve()[1],6)[:,235:1690])
    i+=1
a=cv2.imread("new_full/%d.png"%min(w),0);b=cv2.imread(("new2/f/%d.png" if os.path.exists("new2/f/%d.png"%min(w)) else "new/f/%d.png")%min(w),0);print(len(os.listdir("new_full")),"frames; same picture as the cut one:",(a[:,665:1452]==b[:,:787]).mean())
