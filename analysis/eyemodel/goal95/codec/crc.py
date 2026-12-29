import subprocess,zlib,sys,numpy as np
p=subprocess.Popen(["ffmpeg","-v","error","-i","t/file2.h264","-f","rawvideo","-vf","format=yuv420p,extractplanes=y","-pix_fmt","gray","-"],stdout=subprocess.PIPE);L=[int(l.split()[0]) for l in open("t/f2.crc")];n=bad=0
while True:
    b=p.stdout.read(1920*1080)
    if len(b)<1920*1080 or n>=len(L):break
    bad+=zlib.crc32(b)!=L[n];n+=1
print("frames compared",n,"of",len(L),"| frames that differ:",bad)
