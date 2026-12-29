import subprocess,numpy as np
y=subprocess.run(["ffmpeg","-v","error","-i","t/seg.h264","-frames:v","65","-f","rawvideo","-pix_fmt","gray","-vf","format=yuv420p,extractplanes=y","-"],capture_output=True).stdout;Y=np.frombuffer(y,np.uint8).reshape(-1,1080,1920);A=np.fromfile("t/a.rec",np.uint8).reshape(-1,1088,1920)[:,:1080]
n=min(len(A),len(Y))
for f in list(range(0,6))+[30,59,60,61,64]:
    if f<n:d=A[f]!=Y[f];w=np.argwhere(d);print(f,"different pixels",int(d.sum()),"first at",w[0].tolist() if len(w) else "-","max",int(np.abs(A[f].astype(int)-Y[f]).max()))
print("ALL",n,"frames, different pixels in total:",int((A[:n]!=Y[:n]).sum()))
