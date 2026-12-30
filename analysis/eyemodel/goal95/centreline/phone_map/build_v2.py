import numpy as np,cv2,json,subprocess
T=json.load(open("tracks.json"));LN=["K1","K2","K3","N4","N5"];X0,W,H,S=1040,640,480,2.4
RUN=[("b",49960,49996,50016,"b"),("b",49960,50036,50049,"b2"),("d",42560,42613,42619,"d"),("e",42560,42951,42957,"e")]
cl=cv2.createCLAHE(3.,(8,8));F=[];O=[];Z=np.load("wide.npz")
for r,(n,b,f0,f1,k) in enumerate(RUN):
    y0=460 if n=="b" else 370
    for f in range(f0,f1+1):
        a=cl.apply(np.clip((np.minimum(np.array(Z[str(f)]).astype(float),190)-15)/175*255,0,255).astype(np.uint8))
        O.append(cv2.resize(a[y0:y0+H,X0:X0+W],(1536,1152),interpolation=cv2.INTER_CUBIC))
        F.append(dict(r=r,f=f,y=y0,l=[[[round((p[0]-X0+.5)*S,1),round((p[1]-y0+.5)*S,1)] for p in T[k][str(f)][q]] for q in LN]))
p=subprocess.Popen("ffmpeg -y -loglevel error -f rawvideo -pix_fmt gray -s 1536x1152 -r 10 -i - -c:v libx264 -preset slow -crf 23 -g 1 -pix_fmt yuv420p -movflags +faststart site/m.mp4".split(),stdin=subprocess.PIPE);p.stdin.write(np.array(O).tobytes());p.stdin.close();p.wait()
h=open("page.html",encoding="utf8").read().replace("/*F*/[]",json.dumps(F,separators=(",",":")));open("site/index.html","w",encoding="utf8").write(h)
t="""<script>window.__D={};window.claude={use:async()=>({collection:()=>({get:async()=>({docs:[]})}),doc:p=>({set:async d=>{__D[p]=d},delete:async()=>{delete __D[p]}})})}</script>"""
u="""<script>setTimeout(()=>{const P=document.getElementById('pic'),b=P.getBoundingClientRect(),c=i=>document.getElementById(i).click(),tap=(x,y)=>{for(const n of['pointerdown','pointerup'])P.dispatchEvent(new PointerEvent(n,{pointerId:1,clientX:b.left+x*b.width,clientY:b.top+y*b.height,bubbles:true}))};
P.setPointerCapture=()=>{};c('play');for(let i=0;i<3;i++)c('nxt');setTimeout(()=>{tap(.55,.5);tap(.5,.62);tap(.45,.72);c('ok');c('sure');c('own');tap(.2,.2);tap(.25,.35);c('ok');tap(.3,.6);tap(.28,.7);c('ok');console.log('SAVED '+JSON.stringify(__D));setTimeout(()=>console.log('STATUS '+document.getElementById('st').textContent),300)},900)},1500)</script>"""
open("site_test.html","w",encoding="utf8").write(h.replace("m.mp4","site/m.mp4").replace("<body>","<body>"+t).replace("</body>",u+"</body>"));print(len(F),{k["r"] for k in F})

cv2.imwrite("wide.png",np.vstack([cv2.resize(O[i],(768,576)) for i in(10,30,38,45)]))
