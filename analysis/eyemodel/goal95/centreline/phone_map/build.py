import numpy as np,cv2,json,subprocess
T=json.load(open("tracks.json"));Z=np.load("full.npz");LN=["K1","K2","K3","N4","N5"];X0,W,S=1040,640,2.4
CL=[(49993,50049,380),(42609,42650,270),(42943,43008,230),(63449,63530,170),(42700,42738,300)];OFF={63449:5}
OK={"b":(49996,50016),"b2":(50036,50049),"d":(42613,42619),"e":(42951,42957)}
cl=cv2.createCLAHE(3.,(8,8));sf=cv2.SIFT_create(4000,contrastThreshold=.015);bf=cv2.BFMatcher();F=[];O=[];run=0;VID=[]
for c,(a,b,y0) in enumerate(CL):
    V=Z[str(a-OFF.get(a,0))][OFF.get(a,0):];pv=None;fr=[]
    for f in range(a,b+1):
        im=V[f-a];cur=sf.detectAndCompute(cl.apply(im),None);M=None
        if pv is not None:
            m=[p for p,q in bf.knnMatch(pv[1],cur[1],k=2) if p.distance<.75*q.distance]
            if len(m)>60:
                A,k=cv2.estimateAffine2D(np.float32([pv[0][x.queryIdx].pt for x in m]),np.float32([cur[0][x.trainIdx].pt for x in m]),ransacReprojThreshold=3)
                if A is not None and k.sum()>50 and k.sum()>.3*len(m) and np.abs(A[:,:2]-np.eye(2)).max()<.12:M=np.vstack([A,[0,0,1]])@C
        if M is None:run+=1;M=np.eye(3)
        C=M;pv=cur;l=None
        for n,(p,q) in OK.items():
            if p<=f<=q:l=[[[round((x-X0+.5)*S,1),round((y-y0+.5)*S,1)] for x,y in T[n][str(f)][k]] for k in LN]
        F.append(dict(c=c,f=f,y=y0,l=l,r=run,m=[round(float(v),5) for v in M[:2].ravel()]))
        g=cl.apply(np.clip((np.minimum(im.astype(float),190)-15)/175*255,0,255).astype(np.uint8));fr.append(cv2.resize(g[y0:y0+640,X0:X0+W],(1536,1536),interpolation=cv2.INTER_CUBIC))
    if not __import__('os').path.exists(f'site/c{c}.mp4'):
        p=subprocess.Popen(f"ffmpeg -y -loglevel error -f rawvideo -pix_fmt gray -s 1536x1536 -r 10 -i - -c:v libx264 -preset slow -crf 25 -g 1 -pix_fmt yuv420p -movflags +faststart site/c{c}.mp4".split(),stdin=subprocess.PIPE);p.stdin.write(np.array(fr).tobytes());p.stdin.close();p.wait();
    VID.append(np.hstack([cv2.resize(fr[i],(320,320)) for i in np.linspace(0,len(fr)-1,6).astype(int)]))
    rs=[x["r"] for x in F if x["c"]==c];print("clip",c+1,len(fr),"frames; run lengths",[rs.count(r) for r in sorted(set(rs))])
h=open("page.html",encoding="utf8").read().replace("/*F*/[]",json.dumps(F,separators=(",",":")));open("site/index.html","w",encoding="utf8").write(h);cv2.imwrite("clips.png",np.vstack(VID))
t="""<script>window.__D={};window.claude={use:async()=>({collection:()=>({get:async()=>({docs:[]})}),doc:p=>({set:async d=>{__D[p]=d},delete:async()=>{delete __D[p]}})})}</script>"""
u="""<script>setTimeout(async()=>{const P=document.getElementById('pic'),b=P.getBoundingClientRect(),w=t=>new Promise(r=>setTimeout(r,t)),c=i=>document.getElementById(i).click(),tap=(x,y)=>{for(const n of['pointerdown','pointerup'])P.dispatchEvent(new PointerEvent(n,{pointerId:1,clientX:b.left+x*b.width,clientY:b.top+y*b.height,bubbles:true}))};
c('play');for(let i=0;i<9;i++){c('nxt');await w(150)}tap(.45,.5);tap(.4,.6);c('ok');c('sure');document.querySelectorAll('#cl button')[3].click();await w(900);c('play');await w(100);for(let i=0;i<20;i++){c('nxt');await w(60)}document.querySelector('[data-i="2"]').click();c('mL');tap(.4,.25);tap(.45,.35);tap(.5,.4);c('ok');tap(.3,.5);tap(.28,.6);c('ok');for(let i=0;i<6;i++){c('nxt');await w(80)}
c('mH');tap(.3,.2);tap(.35,.2);tap(.35,.3);c('ok');c('nxt');await w(100);tap(.2,.6);tap(.3,.6);tap(.3,.75);c('ok');await w(400);console.log('SAVED '+JSON.stringify(__D));console.log('LINES '+document.querySelectorAll('#g polyline').length+' '+document.getElementById('st').textContent)},1200)</script>"""
open("site_test.html","w",encoding="utf8").write(h.replace("'c'+c","'site/c'+c").replace("<body>","<body>"+t).replace("</body>",u+"</body>"))
