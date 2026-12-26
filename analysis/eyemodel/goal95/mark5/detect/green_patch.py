import re
s=open("page.html",encoding="utf8").read()
def r(a,b):
    global s;assert s.count(a)==1,(a[:70],s.count(a));s=s.replace(a,b)
r("if(!q||redo===id)continue;const c=COL","if(!q||redo===id||m.kind==='lash'&&!$('kg').checked&&id!==sel)continue;const c=COL")
r('<label><input type="checkbox" id="kl">','<label><input type="checkbox" id="kg" checked>Your green lashes</label><label><input type="checkbox" id="kl">')
r("function pick(p,ok){let b=null,d=14/s;for(const id in I){","function pick(p,ok){let b=null,d=14/s;for(const id in I){if(I[id].kind==='lash'&&!$('kg').checked&&id!==sel)continue;")
r("$('va').onclick=grid;","$('va').onclick=grid;$('kg').checked=localStorage.green!=='0';$('kg').onchange=()=>{$('kg').blur();localStorage.green=$('kg').checked?'1':'0';ui()};")
open("page_new9.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
L=open("_test/t12.mjs").read().splitlines();i=[k for k,l in enumerate(L) if l.startswith("for(const n of")][0]
L=L[:i]+'''await ev("localStorage.clear();location.hash='42713'");await c('Page.reload');await w(2500);
const n=()=>ev("document.querySelectorAll('#g path[stroke=\\"#5ee05e\\"]').length+' green, box '+document.getElementById('kg').checked+', text '+document.getElementById('kg').parentElement.textContent");
console.log(await n());await ev("document.getElementById('kg').click()");await w(300);console.log('off',await n());await c('Page.reload');await w(2500);console.log('reload',await n());
await ev("[...document.querySelectorAll('#list button')].find(b=>b.textContent.includes('Lash 5')).click()");await w(300);console.log('selected one',await n());
await c('Browser.close');ch.kill();process.exit(0);'''.replace("const n=","const ng=").replace("await n()","await ng()").splitlines()
open("_test/t14.mjs","w").write("\n".join(L))
