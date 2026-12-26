import re
s=open("page_new.html",encoding="utf8").read()
def r(a,b,n=1):
    global s;assert s.count(a)==n,(a[:70],s.count(a));s=s.replace(a,b)
r("#in{position:absolute;","#w1,#w2{position:absolute;top:0;bottom:0;left:0;width:100%;overflow:hidden}#w2{display:none;left:50%;width:50%;border-left:2px solid #fff}.split #w1{width:50%}.split #w2{display:block}.xh{position:absolute;width:15px;height:15px;margin:-8px 0 0 -8px;border:2px solid #fff;border-radius:50%;box-shadow:0 0 0 1px #000;pointer-events:none;display:none}#tag2{position:absolute;left:12px;top:56px;font-weight:700;font-size:18px;background:#000a;padding:4px 10px;border-radius:8px;pointer-events:none}.in{position:absolute;")
r("#in img,#in svg{",".in img,.in svg{");r("#in svg{overflow",".in svg{overflow")
r('<div id="in"><img id="im" alt="" draggable="false"><div id="ly"></div><svg viewBox="0 0 960 1080"><g id="g"></g></svg></div>','<div id="w1"><div id="in" class="in"><img id="im" alt="" draggable="false"><div id="ly"></div><svg viewBox="0 0 960 1080"><g id="g"></g></svg></div><i class="xh" id="x1"></i></div><div id="w2"><div id="in2" class="in"><img id="im2" alt="" draggable="false"><div id="ly2"></div><svg viewBox="0 0 960 1080"><g id="g2"></g></svg></div><i class="xh" id="x2"></i><div id="tag2"></div></div>')
r('<div id="vw"><button id="va">','<div id="vw"><button id="sb" aria-pressed="false">Side by side (B)</button><button id="va">')
r("let F=[],B=[]","let split=false;const pw=()=>split?pic.clientWidth/2:pic.clientWidth,loc=e=>{const b=pic.getBoundingClientRect(),x=e.clientX-b.left;return[split&&x>=pw()?x-pw():x,e.clientY-b.top]};\nlet F=[],B=[]")
r("$('g').innerHTML=h}","$('g').innerHTML=h;$('g2').innerHTML=split?h:''}")
r("function place(){const w=pic.clientWidth,","function place(){const w=pw(),")
r("$('in').style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')';im.style.imageRendering=s>6?'pixelated':'auto';","$('in').style.transform=$('in2').style.transform='translate('+tx+'px,'+ty+'px) scale('+s+')';im.style.imageRendering=$('im2').style.imageRendering=s>6?'pixelated':'auto';")
r("s=Math.min(pic.clientWidth/w,","s=Math.min(pw()/w,");r("tx=(pic.clientWidth-w*s)/2","tx=(pw()-w*s)/2");r("const W=pic.clientWidth/s","const W=pw()/s");r("-ty/s,pic.clientWidth/s,","-ty/s,pw()/s,")
r("im.src=src('raw',fn());layers()","im.src=src('raw',fn());if(split)$('im2').src=im.src;layers()")
r("L=$('ly');while(","L=$(split?'ly2':'ly');$(split?'ly':'ly2').textContent='';while(")
r("im.style.filter='brightness(","im.style.filter=$('im2').style.filter='brightness(")
r("$('tag').textContent='Clip '+(cp()+1)+'   frame '+(f-a+1)+' of '+n+'   ('+fn()+')   '+(vs.length?vs.map(k=>VL.find(v=>v[0]===k)[1]).join(' + '):'Raw');","{const nm=vs.length?vs.map(k=>VL.find(v=>v[0]===k)[1]).join(' + '):'Raw';$('tag').textContent='Clip '+(cp()+1)+'   frame '+(f-a+1)+' of '+n+'   ('+fn()+')   '+(split?'Raw':nm);$('tag2').textContent=vs.length?nm:'Raw. Up or down arrow picks a view'}$('sb').setAttribute('aria-pressed',split);")
r("const at=e=>{const b=pic.getBoundingClientRect();return[(e.clientX-b.left-tx)/s,(e.clientY-b.top-ty)/s]};","""const at=e=>{const q=loc(e);return[(q[0]-tx)/s,(q[1]-ty)/s]};
// side by side: raw left, ticked views right, same place and zoom; a ring shows the mouse position in the other picture
function setSplit(v){const w=pw();split=v;pic.classList.toggle('split',v);tx+=(pw()-w)/2;try{localStorage.split=v?'1':''}catch(e){}go(f);place()}
const ring=e=>{const q=loc(e),b=pic.getBoundingClientRect(),R=split&&e.clientX-b.left>=pw();for(const[i,on]of[['x1',R],['x2',split&&!R]]){const x=$(i);x.style.display=on?'block':'none';x.style.left=q[0]+'px';x.style.top=q[1]+'px'}};pic.addEventListener('pointermove',ring);pic.addEventListener('pointerleave',()=>{$('x1').style.display=$('x2').style.display='none'});""")
r("const b=pic.getBoundingClientRect();zoom(Math.exp(-e.deltaY*.0015),e.clientX-b.left,e.clientY-b.top)","const q=loc(e);zoom(Math.exp(-e.deltaY*.0015),q[0],q[1])")
r("pic.className=tool||redo||link?'draw':'sel';","pic.className=(tool||redo||link?'draw':'sel')+(split?' split':'');")
r("$('va').onclick=grid;","$('va').onclick=grid;$('sb').onclick=()=>setSplit(!split);")
r("v:grid,r:","v:grid,b:()=>setSplit(!split),r:")
r("go(i0<0?0:i0);lashes();","go(i0<0?0:i0);try{if(localStorage.split)setSplit(true)}catch(e){}lashes();")
r("Left and right arrows step frames,","B shows raw and a view side by side. Left and right arrows step frames,")
open("page_new2.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
