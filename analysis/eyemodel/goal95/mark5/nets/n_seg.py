# UCS (curves) or OpenIRIS (eye parts) in their own venvs. usage: n_seg.py ucs|iris [step]
import sys,os,json,numpy as np,cv2
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));T="D:/Komisaruk_Lab/Iris Study/TOOLS/";L=json.load(open(D+"/frames.json"));S=L[::int(sys.argv[2])] if len(sys.argv)>2 else L;I=lambda f:cv2.imread(f"{D}/f/{f}.png",0)
def out(k,f,a):os.makedirs(f"{D}/v/{k}",exist_ok=True);cv2.imwrite(f"{D}/v/{k}/{f}.png",a)
if sys.argv[1]=="ucs":
    sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2");import mc2_gpu as gp;gp.acquire("mark5 UCS")
    sys.path.insert(0,T+"UCS");import run_lash as U,torch;m=U.load("cuda");m.image_encoder.half();cl=cv2.createCLAHE(3.,(8,8))
    for c,f in S:p=U.run_tile(m,cl.apply(I(f)),1.0,"cuda");out("ucs",f,(p.clip(0,1)*255).astype(np.uint8))
    print("ucs",p.max(),torch.cuda.max_memory_allocated()/1e9);gp.release()
else:
    sys.path.insert(0,T+"OpenIRIS");import run_lash as U,onnxruntime as ort;so=ort.SessionOptions();so.intra_op_num_threads=4;s=ort.InferenceSession(U.MODEL,so,providers=["CPUExecutionProvider"])
    K=[(0,(200,200,200),.25),(1,(255,140,30),.45),(2,(60,60,255),.5),(3,(60,230,60),.6)]
    for c,f in S:
        g=I(f);h=round(960*480/1080);z=cv2.copyMakeBorder(cv2.resize(g,(h,480),interpolation=cv2.INTER_AREA),0,0,(640-h)//2,640-h-(640-h)//2,cv2.BORDER_REPLICATE);p=U.infer(s,z)[:,:,(640-h)//2:(640-h)//2+h]
        o=np.repeat(np.clip(g*1.2,0,200)[...,None],3,2)
        for k,col,w in K:a=cv2.resize(p[k],(960,1080)).clip(0,1)[...,None]*w;o=o*(1-a)+np.array(col,float)*a
        out("irisnet",f,o.clip(0,255).astype(np.uint8))
    print("iris",p.reshape(4,-1).max(1))
