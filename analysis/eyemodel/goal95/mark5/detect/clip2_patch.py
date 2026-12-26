import re
s=open("page.html",encoding="utf8").read()
def r(a,b,n=1):
    global s;assert s.count(a)==n,(a[:70],s.count(a));s=s.replace(a,b)
r("let grp=false,OUT=","const GL2=[8,7,11,17,14,2,16,6,1,4,5,15,23,26],inG=q=>q.view==='clip5'&&GL.includes(q.line)||q.view==='clip2'&&GL2.includes(q.line),ok_=q=>q.view==='clip2'?200+q.line:q.line,hasG=()=>cp()===4||cp()===1;let grp=false,OUT=")
r("function group(){if(cp()!==4||","function group(){if(!hasG()||")
r("t.q.view==='clip5'&&GL.includes(t.q.line)","inG(t.q)");r("!OUT.has(t.q.line)","!OUT.has(ok_(t.q))")
r("!(tl.view==='clip5'&&GL.includes(tl.line))","!inG(tl)");r("OUT.has(tl.line)?'Put","OUT.has(ok_(tl))?'Put")
r("OUT.has(tl.line)?OUT.delete(tl.line):OUT.add(tl.line)","OUT.has(ok_(tl))?OUT.delete(ok_(tl)):OUT.add(ok_(tl))")
r("name:'clump 8, 26, 7…'","name:cp()===1?'clump in clip 2':'clump 8, 26, 7…'")
r("if(cp()!==4)go(ix(42716))","if(!hasG())go(ix(42716))")
open("page_new11.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
L=open("_test/t12.mjs").read().splitlines();i=[k for k,l in enumerate(L) if l.startswith("for(const n of")][0]
L=L[:i]+'''for(const n of [42625,42716]){await ev("localStorage.clear();location.hash='"+n+"'");await c('Page.reload');await w(2500);await ev("document.getElementById('gc').click()");await w(700);
console.log(n,await ev("location.hash"),await ev("document.querySelectorAll('#g path[stroke=\\"#ffd83c\\"]').length"),'shadow paths',await ev("document.querySelectorAll('#g path[stroke=\\"#5ff0e6\\"]').length"),await ev("tag.textContent"));
if(n===42625){const S=await c('Page.captureScreenshot',{format:'png'});fs.writeFileSync('shot.png',Buffer.from(S.data||S.result?.data||'','base64'))}}
await c('Browser.close');ch.kill();process.exit(0);'''.splitlines()
open("_test/t17.mjs","w").write("\n".join(L))
