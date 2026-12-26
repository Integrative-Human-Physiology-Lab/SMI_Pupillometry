import json,re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("let grp=false;","let grp=false,OUT=new Set([5]);try{const o=localStorage.clumpOut;if(o)OUT=new Set(JSON.parse(o))}catch(e){}")
r("return t.map(t=>({p:t.p,uv:","return t.filter(t=>!OUT.has(t.q.line)).map(t=>({p:t.p,uv:")
r('<button data-s="unsure">Not sure</button></div></div>','<button data-s="unsure">Not sure</button></div><button id="gout" hidden></button></div>')
r("document.querySelectorAll('#tr button').forEach(b=>b.setAttribute('aria-pressed',J[vid(tl)]?.says===b.dataset.s))}","document.querySelectorAll('#tr button[data-s]').forEach(b=>b.setAttribute('aria-pressed',J[vid(tl)]?.says===b.dataset.s));$('gout').hidden=!(tl.view==='clip5'&&GL.includes(tl.line));$('gout').textContent=OUT.has(tl.line)?'Put back in the clump':'Take out of the clump'}")
r("$('va').onclick=grid;","$('va').onclick=grid;$('gout').onclick=()=>{if(!tl)return;OUT.has(tl.line)?OUT.delete(tl.line):OUT.add(tl.line);try{localStorage.clumpOut=JSON.stringify([...OUT])}catch(e){}phKey='';ui()};const SL=['h0','h1','hm','ht','hu','hw','hz','ha'];try{const o=JSON.parse(localStorage.sliders||'null');if(o)SL.forEach((k,i)=>$(k).value=o[i])}catch(e){}addEventListener('input',e=>{if(SL.includes(e.target.id))try{localStorage.sliders=JSON.stringify(SL.map(k=>$(k).value))}catch(e){}});")
r("{clump:grp,","{clump:grp,out:[...OUT],")
c=json.load(open("live.json"))["cast"]
if c:
    for i,k in(("h0","top"),("h1","bottom"),("hm","bulge"),("ht","tilt"),("hu","up"),("hw","thick"),("hz","size"),("ha","around")):
        if k in c:s,n=re.subn(r'(<input id="%s"[^>]*value=")[^"]*'%i,lambda m:m.group(1)+str(c[k]),s);assert n==1
open("page_new5.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
