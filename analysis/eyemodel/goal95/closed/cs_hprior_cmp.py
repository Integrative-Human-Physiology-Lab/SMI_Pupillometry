import numpy as np,json
O="./"; R={}; sc={}
def H(t):
    z=np.load(f"str_{t}.npz"); d=np.load(f"strands3d_{t}.npz"); r={}
    for nm,nl in (("up","upper"),("lo","lower")):
        X=d[nl+"_pts_eye_mm"]; L=np.linalg.norm(np.diff(X,axis=1),axis=2).sum(1); h=np.linalg.norm(X,axis=2)-13.36; r[nl]=(h[:,10],h[:,-1],L,z[nm+"_c"])
    return r
A={k:H(t) for k,t in (("0.5","hpr_0.5"),("1","csh_off"),("1.5","hpr_1.5"))}; out={}
for ly in ("upper","lower"):
    for k in A:
        m,t,L,c=A[k][ly]; b=A["1"][ly]; out[f"{ly} prior x{k}"]=dict(mid_height_p10_50_90=np.percentile(m,[10,50,90]).round(2).tolist(),tip_height=np.percentile(t,[10,50,90]).round(2).tolist(),length=np.percentile(L,[10,50,90]).round(2).tolist(),image_shape_shift_px_median=float(np.median(np.linalg.norm(c-b[3],axis=2)).round(2)),per_strand_corr_tip_with_x1=float(np.corrcoef(t,b[1])[0,1].round(2)),per_strand_corr_len=float(np.corrcoef(L,b[2])[0,1].round(2)))
for ly in ("upper","lower"):
    for q,i in (("tip height",1),("length",2)): out[f"{ly} {q}: d ln(median)/d ln(prior)"]=float(np.log(np.median(A["1.5"][ly][i])/np.median(A["0.5"][ly][i]))/np.log(3))
print(json.dumps(out,indent=0)); json.dump(out,open("height_prior_test.json","w"),indent=1)
