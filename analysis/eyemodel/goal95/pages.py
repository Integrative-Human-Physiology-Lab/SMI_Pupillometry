"""start all lash pages from the repo and keep them up:  python pages.py   (plan 8766, video 8767, marking 8765, blind marking 8771, review 8772, review of the 13 fresh blinks 8773)"""
import subprocess,sys,time,os
H=os.path.dirname(os.path.abspath(__file__));P={8765:"mark5/server.py",8766:"dashboard/dash.py",8767:"lashview/serve.py",8771:"centreline/blindmark/server.py",8772:"centreline/REVIEW/server.py"};P[8773]=P[8774]=P[8772];import lashdata as L;E={8773:{"LASH_DATA":L.DATA+"new_blinks","REVIEW_PORT":"8773"},8774:{"LASH_DATA":L.DATA+"new_blinks","REVIEW_PORT":"8774","REVIEW_PAGE":"page_compare.html","REVIEW_DIR":L.DATA+"new_blinks/centreline/review_compare"}};R={};N={k:0 for k in P}
while True:
    for k,f in P.items():
        if k not in R or R[k].poll() is not None:
            if N[k]>5:continue
            N[k]+=1;print(time.strftime("%H:%M:%S"),"start",k,f,flush=True);R[k]=subprocess.Popen([sys.executable,os.path.join(H,"run.py"),f],env=dict(os.environ,**E.get(k,{})),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(5)
