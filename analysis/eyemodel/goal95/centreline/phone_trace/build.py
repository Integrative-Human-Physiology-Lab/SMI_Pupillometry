import re
import json
SEED=json.dumps(json.load(open("seed.json")))
F=re.search(r"const F=(\[.*?\]),S=2\.4",open("../phone_map/site/index.html",encoding="utf8").read(),re.S).group(1)
import json,numpy as np
D=json.loads(F);old=None;H=np.eye(3)      # tracking breaks: assume no motion over that single step instead of restarting
for i,q in enumerate(D):
    m=np.vstack([np.array(q["m"]).reshape(2,3),[0,0,1]])
    if i and D[i-1]["c"]!=q["c"]:H=np.eye(3)
    elif i and rr!=q["r"]:H=last
    if i and D[i-1]["c"]==q["c"] and rr!=q["r"]:print("break clip",q["c"]+1,"frame",q["f"])
    rr=q["r"];last=m@H;q["m"]=[round(float(v),5) for v in last[:2].ravel()]
for q in D:q["r"]=q["c"]
F=json.dumps([dict(c=q["c"],f=q["f"],y=q["y"]) for q in D],separators=(",",":"))
h=open("page.html",encoding="utf8").read().replace("/*F*/[]",F).replace("/*SEED*/[]",SEED);open("site/index.html","w",encoding="utf8").write(h)
t="""<script>window.__D={};window.onerror=(m,a,l,c)=>console.log('ERR '+m+' '+l+':'+c);window.claude={use:async()=>({collection:()=>({get:async()=>({docs:[]})}),doc:p=>({set:async d=>{__D[p]=d}})})}</script>"""
u="""<script>setTimeout(async()=>{const P=document.getElementById('pic'),w=t=>new Promise(r=>setTimeout(r,t)),c=i=>document.getElementById(i).click(),ev=(n,x,y)=>{const b=P.getBoundingClientRect();P.dispatchEvent(new PointerEvent(n,{pointerId:1,clientX:b.left+x*b.width,clientY:b.top+y*b.height,bubbles:true}))},tap=(x,y)=>{ev('pointerdown',x,y);ev('pointerup',x,y)},st=()=>console.log('SAY '+document.getElementById('n').textContent+' | '+document.getElementById('say').textContent+' | f'+document.getElementById('pos').value+' ok='+document.getElementById('ok').textContent);
st();c('ok');await w(400);st();c('ok');await w(400);const k=document.querySelectorAll('#g circle')[4],R=P.getBoundingClientRect(),x=k.cx.baseVal.value/1536,y=k.cy.baseVal.value/1536;ev('pointerdown',x,y);ev('pointermove',x+.02,y+.03);ev('pointerup',x+.02,y+.03);await w(200);st();c('ok');await w(400);c('gone');await w(400);st();
c('add');tap(.62,.3);tap(.6,.4);tap(.55,.5);tap(.5,.55);c('ok');await w(500);st();c('ok');await w(400);st();c('undo');await w(200);st();document.querySelectorAll('#cl button')[3].click();await w(1200);st();document.querySelectorAll('#cl button')[0].click();await w(1200);document.querySelector('[data-n="1"]').click();await w(300);c('nxt');await w(400);console.log('SAVED '+JSON.stringify(__D));st()},1500)</script>"""
open("site_test.html","w",encoding="utf8").write(h.replace("'c'+c+'.mp4'","'site/c'+c+'.mp4'").replace("fetch('motion.json')","fetch('site/motion.json')").replace("<body>","<body>"+t).replace("</body>",u+"</body>"))
print(len(h),h.count('"c":0'))

open("site_shot.html","w",encoding="utf8").write(h.replace("'c'+c+'.mp4'","'site/c'+c+'.mp4'").replace("fetch('motion.json')","fetch('site/motion.json')").replace("seek((t[0]??B[c])-B[c])","seek(20)"))
