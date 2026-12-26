import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r('<button id="re">Redraw in this frame</button>','<button id="sn">Snap onto the lash</button><button id="re">Redraw in this frame</button>')
r("$('list').innerHTML=Object.entries(I)","{const q=I[sel],o=q&&q.kind==='lash'&&q.keys[fn()],t=TK[sel],k=t&&JSON.stringify(t.keys)===JSON.stringify(q?.keys);$('sn').hidden=!o;$('sn').disabled=!k||!t.clean?.[fn()];$('sn').textContent=k?'Snap onto the lash':'Snap: getting ready…'}$('list').innerHTML=Object.entries(I)")
r("$('re').onclick=","$('sn').onclick=()=>{const c=TK[sel]?.clean?.[fn()],n=fn();if(c)change(sel,()=>{I[sel].keys[n]=c})};\nsetInterval(async()=>{if(!Object.entries(I).some(([k,q])=>q.kind==='lash'&&(!TK[k]||JSON.stringify(TK[k].keys)!==JSON.stringify(q.keys))))return;try{TK=(await(await fetch('/lines.json')).json()).tracks||{};ui()}catch{}},3000);\n$('re').onclick=")
open("page_new8.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
