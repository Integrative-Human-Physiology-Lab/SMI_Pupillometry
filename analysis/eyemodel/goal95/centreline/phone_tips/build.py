import numpy as np,cv2,subprocess,json
cl=cv2.createCLAHE(3.0,(5,5));Y=(60,800);S=1036;C=[("b",49960,49993,50049),("d",42560,42609,42650),("e",42560,42943,43008),("c",63310,63444,63530),("a",42560,42700,42738)];M=[]
for n,b,f0,f1 in C:
    a=np.load(f"../phone_streak/vid/w{b}.npy",mmap_mode="r")[f0-b:f1-b+1];O=[]
    for im in a:
        q=np.clip((np.minimum(np.array(im[Y[0]:Y[1]]).astype(float),190)-15)/175*255,0,255).astype(np.uint8);O.append(cl.apply(cv2.resize(q,(S,S),interpolation=cv2.INTER_CUBIC)))
    q=subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","gray","-s",f"{S}x{S}","-r","30","-i","-","-c:v","libx264","-preset","slow","-crf","25","-g","6","-bf","0","-pix_fmt","yuv420p","-movflags","+faststart",f"site/{n}.mp4"],stdin=subprocess.PIPE);q.stdin.write(np.array(O).tobytes());q.stdin.close();q.wait()
    M.append(dict(n=n,f0=f0,len=len(O)));cv2.imwrite(f"m_{n}.png",np.hstack([cv2.resize(O[i],(250,250)) for i in np.linspace(0,len(O)-1,8).astype(int)]))
h=open("page.html",encoding="utf8").read().replace("/*M*/[]",json.dumps(M)).replace("/*G*/0",json.dumps([820,60+Y[0],S/740]));open("site/index.html","w",encoding="utf8").write(h);print(M)
