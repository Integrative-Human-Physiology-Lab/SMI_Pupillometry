# photo-trained shadow detector SSISv2 (all detections above a low threshold) on every frame. usage: n_ssis.py [step]
import sys,os,json;sys.path.insert(0,"C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/montecarlo_v2");import mc2_gpu as gp;gp.acquire("mark5 SSISv2")
st=int(sys.argv[1]) if len(sys.argv)>1 else 1;sys.argv=["x","ssisv2"];sys.path.insert(0,"D:/Komisaruk_Lab/Iris Study/BENCHMARK/code_t23");import run_ssis as R,numpy as np,cv2,torch
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));L=json.load(open(D+"/frames.json"))[::st];os.makedirs(D+"/v/shadownet",exist_ok=True)
c=R.get_cfg();c.merge_from_file(R.TOOL+"/src/configs/SSIS/MS_R_101_BiFPN_SSISv2_demo.yaml");c.MODEL.WEIGHTS=R.TOOL+"/weights/model_ssisv2_final.pth";c.MODEL.FCOS.INFERENCE_TH_TEST=.05;c.MODEL.BiFPN.NORM="BN";c.MODEL.DEVICE="cuda";c.freeze();p=R.DefaultPredictor(c);n=[]
for k,f in L:
    g=cv2.imread(f"{D}/f/{f}.png",0);b=np.repeat(g[:,:787,None],3,2);R.RAW.clear();b=np.ascontiguousarray(b)
    with torch.no_grad():p.model([{"image":torch.as_tensor(p.aug.get_transform(b).apply_image(b).astype("float32").transpose(2,0,1)),"height":1080,"width":787}])
    o=np.repeat(np.clip(g*1.2,0,200)[...,None],3,2).astype(np.uint8);M=R.RAW.get("masks",[]);n.append(len(M));z=[]
    for i in range(len(M)):
        s=R.RAW["cls"][i]==1;v=float(R.RAW["scores"][i]);col=(255,140,30) if s else (60,230,60);m=np.zeros(g.shape,np.uint8);m[:,:787]=M[i];y,x=np.nonzero(m)
        if not len(x):continue
        o[m>0]=(o[m>0]*.65+np.array(col)*.35).astype(np.uint8);k_,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(o,k_,-1,col,1);z.append((int(x.mean()),int(y.mean()),f"{'shadow' if s else 'object'} {v:.2f}",col))
    for x,y,t,col in z:cv2.putText(o,t,(x,y),0,.5,(0,0,0),3,cv2.LINE_AA);cv2.putText(o,t,(x,y),0,.5,col,1,cv2.LINE_AA)
    cv2.imwrite(f"{D}/v/shadownet/{f}.png",o)
print("ssis detections per frame",np.mean(n),max(n),torch.cuda.max_memory_allocated()/1e9);gp.release()
