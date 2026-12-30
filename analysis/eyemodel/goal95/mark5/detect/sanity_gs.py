# the global search on three planted answers. PASS = in-fit score at least 95 % of the true answer's in all three
exec(open(__import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))+"/detect/gsearch.py").read())
t=time.time();DI=dic(D14);print("grid cast: %d patterns, %.0f s, GPU %d MB"%(G14*K,time.time()-t,torch.cuda.max_memory_allocated()//2**20),flush=True);DW={d:setup(d,0) for d in(-70,-30,30,70)};DWI={d:dic(DW[d]) for d in DW}
for pl in range(3):
    rng.manual_seed(100+pl);PA=rnd(G14)
    with torch.no_grad():A0=model(PA,D14,list(use))[0]
    YA=plant(A0,.25);Yf[:]=YA
    with torch.no_grad():tru=max(float(expl(torch.cat([PA[...,:5],torch.log(torch.expm1(torch.nn.functional.softplus(PA[...,5:])*k))],-1),D14,list(use)).mean()) for k in np.geomspace(.005,5,60))
    t=time.time();r=gfit(DI,D14,YA);q=PA[0].cpu().numpy();w=np.array([gfit(DWI[d],DW[d],YA)[0] for d in DW]);pr=np.stack(r[4]);H=lambda p:p[:,0]*2+p[:,1]*4
    print("plant %d: true answer %.3f | unseen %.3f, in the fit %.3f (grid only %.3f) = %.0f %% of the truth | height 2 mm along the lash, found vs true: corr %s, median error %.2f mm | wrong places best %.3f | %.0f s"%(pl,tru,r[0],r[1],r[2],100*r[1]/tru,[round(float(np.corrcoef(H(p),H(q))[0,1]),2) for p in pr],np.median([np.abs(H(p)-H(q)) for p in pr]),w.max(),time.time()-t),flush=True)
