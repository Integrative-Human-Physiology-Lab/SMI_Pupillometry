# feather: everything a normal H.264 decoder hides (lab Cloner recordings: Baseline, CAVLC, one reference). wraps ../codec/wb264.exe. check() compares every pixel with ffmpeg
import subprocess,os,tempfile,numpy as np
EXE=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","codec","wb264.exe");K=dict(rec=(np.uint8,(1088,1920)),pre=(np.uint8,(1088,1920)),pred=(np.uint8,(1088,1920)),lev=(np.int16,(272,480,16)),mv=(np.int16,(272,480,2)),mbt=(np.uint8,(68,120)),qp=(np.uint8,(68,120)),bits=(np.uint16,(68,120)))
def decode(video,out,n=60,first=0):
    """decode frames first..first+n-1 -> dict of arrays (rec final, pre before smoothing, pred copied picture, lev stored numbers, mv copy vectors in quarter px, mbt block kind: <10 full-frame style, 20 skipped, qp, bits)"""
    p=subprocess.run(["ffprobe","-v","error","-select_streams","v","-show_entries","stream=codec_name,profile,width,height","-of","csv=p=0",video],capture_output=True,text=True).stdout.strip()
    if p!="h264,Constrained Baseline,1920,1080":raise ValueError("this decoder only knows the lab Cloner format (H.264 Constrained Baseline, 1920x1080); this file is: "+p)
    os.makedirs(out,exist_ok=True);h=os.path.join(out,"s.h264");subprocess.run(["ffmpeg","-v","error","-y","-i",video,"-map","0:v","-c","copy","-an","-frames:v",str(first+n),"-bsf:v","h264_mp4toannexb",h],check=True);r=subprocess.run([EXE,h,os.path.join(out,"o"),str(first),str(n)],capture_output=True,text=True)
    if r.returncode:raise RuntimeError("not a recording this decoder knows: "+r.stderr.strip())
    return {k:np.fromfile(os.path.join(out,"o."+k),t).reshape((-1,)+s) for k,(t,s) in K.items()}
def check(out,first=0):
    a=np.fromfile(os.path.join(out,"o.rec"),np.uint8).reshape(-1,1088,1920)[:,:1080];y=subprocess.run(["ffmpeg","-v","error","-i",os.path.join(out,"s.h264"),"-f","rawvideo","-vf","format=yuv420p,extractplanes=y","-pix_fmt","gray","-"],capture_output=True).stdout;y=np.frombuffer(y,np.uint8).reshape(-1,1080,1920)[first:first+len(a)];return len(a),int((a!=y).sum())
