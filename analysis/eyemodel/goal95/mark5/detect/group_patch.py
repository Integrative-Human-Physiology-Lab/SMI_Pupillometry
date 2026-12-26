import re
s=open("page.html",encoding="utf8").read()
def r(a,b,n=1):
    global s;assert s.count(a)==n,(a[:80],s.count(a));s=s.replace(a,b)
r('<button id="fo" aria-pressed="true">Follow lashes</button></div>','<button id="fo" aria-pressed="true">Follow lashes</button><button id="gc" aria-pressed="false">Clump shadow (K)</button></div>')
r('<label>Lamp higher or lower <b id="hvu">','<div id="gx" style="display:none;flex-direction:column;gap:8px"><label>Middle of the clump bulges out <b id="hvm"></b><input id="hm" type="range" min="-3" max="5" step=".1" value="0"></label><label>Right side higher than left <b id="hvt"></b><input id="ht" type="range" min="-5" max="5" step=".1" value="0"></label></div><label>Lamp higher or lower <b id="hvu">')
r("function cast(P,a,b,up,lamp,cl){","function cast(P,a,b,up,lamp,cl,E){");r("if(!cl&&P[0][1]>P[P.length-1][1])","if(!E&&!cl&&P[0][1]>P[P.length-1][1])");r("const e=a+(b-a)*(cl?","const e=E?E[i]:a+(b-a)*(cl?")
r("function lash(){if(!GE)return null;","""// Valentin's first clump: these traced lines (clip 5) are one shape; height is a smooth map over the clump, the same in every frame
const GL=[8,26,7,15,24,11,17,14,1,2,4,5,6,16,102,103];let grp=false;
function group(){if(cp()!==4||!MO||!G.state[f])return null;const k=$('kt').checked;$('kt').checked=true;const c=CA.get(f);CA.delete(f);const t=traced().filter(t=>t.q.view==='clip5'&&GL.includes(t.q.line));$('kt').checked=k;if(c)CA.set(f,c);else CA.delete(f);if(!t.length)return null;const A=t.flatMap(t=>t.q.pts),X=A.map(p=>p[0]),Y=A.map(p=>p[1]),a=Math.min(...X),b=Math.max(...X),c0=Math.min(...Y),d=Math.max(...Y);return t.map(t=>({p:t.p,uv:t.q.pts.map(p=>[(p[0]-a)/(b-a),(p[1]-c0)/(d-c0)])}))}
const gh=u=>Math.max(0,+$('h0').value+($('h1').value-$('h0').value)*u[1]+4*u[1]*(1-u[1])*$('hm').value+(u[0]-.5)*$('ht').value);
const throwS=l=>l.g?l.g.map(t=>cast(t.p,0,0,+$('hu').value,LP,false,t.uv.map(gh))):[cast(l.p,+$('h0').value,+$('h1').value,+$('hu').value,LP,l.z)];
function lash(){if(!GE)return null;if(grp){const g=group();return g?{id:'clumpA',name:'clump 8, 26, 7…',g,p:g[0].p}:null}""")
r("if(o&&o.fits){$('h0').value=o.h[0];$('h1').value=o.h[1];$('hu').value=o.up;LP=o.lamp}","if(o&&o.fits){$('h0').value=o.h[0];$('h1').value=o.h[1];$('hu').value=o.up;LP=o.lamp;if(o.bulge!=null){$('hm').value=o.bulge;$('ht').value=o.tilt}}")
r("$('hv0').textContent=","$('gx').style.display=l.g?'flex':'none';$('hvm').textContent=(+$('hm').value).toFixed(1)+' mm';$('hvt').textContent=(+$('ht').value).toFixed(1)+' mm';$('hv0').textContent=")
r("!cast(l.p,+$('h0').value,+$('h1').value,+$('hu').value,LP,l.z).length?","!throwS(l).some(p=>p.length)?")
r("{const l=lash();if(l){const p=cast(l.p,+$('h0').value,+$('h1').value,+$('hu').value,LP,l.z);if(p.length>1)h+=","""{const l=lash();if(l&&l.g){for(const t of l.g)h+='<path d="'+path(t.p)+'" fill="none" stroke="#ffd83c" stroke-width="'+2/s+'" stroke-linejoin="round"/>';const d=throwS(l).filter(p=>p.length>1).map(p=>path(p)).join('');h+='<path d="'+d+'" fill="none" stroke="#5ff0e6" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" opacity=".28"/><path d="'+d+'" fill="none" stroke="#5ff0e6" stroke-width="'+1.6/s+'" stroke-dasharray="'+7/s+' '+4/s+'"/>'}else if(l){const p=throwS(l)[0];if(p.length>1)h+=""")
r("...(ok?{lamp:LP,h,up,pts:cast(l.p,h[0],h[1],up,LP,l.z).map(p=>p.map(v=>+v.toFixed(1)))}:{})","...(ok?{lamp:LP,h,up,...(l.g?{bulge:+$('hm').value,tilt:+$('ht').value,lines:throwS(l).map(q=>q.map(p=>p.map(v=>+v.toFixed(1))))}:{pts:throwS(l)[0].map(p=>p.map(v=>+v.toFixed(1)))})}:{})")
r("for(const k of['h0','h1','hu']){$(k).oninput=()=>{shadowUI();draw()}","for(const k of['h0','h1','hu','hm','ht']){$(k).oninput=()=>{shadowUI();draw();live()}")
r("LP=e.target.dataset.l;shadowUI();draw()}","LP=e.target.dataset.l;shadowUI();draw();live()}")
r("$('va').onclick=grid;","$('va').onclick=grid;const setG=()=>{grp=!grp;if(grp){sel=null;tl=null;if(cp()!==4)go(ix(42716));hide=false}ui();if(grp)$('sd').scrollIntoView({block:'nearest'})};$('gc').onclick=setG;")
r("v:grid,b:","v:grid,k:setG,b:")
r("$('sb').setAttribute('aria-pressed',split);","$('sb').setAttribute('aria-pressed',split);$('gc').setAttribute('aria-pressed',grp);")
r("{sel=pick(p);tl=sel?null:near(p);ui()}","{sel=pick(p);tl=sel?null:near(p);if(sel||tl)grp=false;ui()}")
r("setTool(null);sel=id;","setTool(null);sel=id;grp=false;")
r("const o={traced:$('kt').checked,","const o={cast:$('sd').style.display==='flex'?{clump:grp,top:+$('h0').value,bottom:+$('h1').value,bulge:+$('hm').value,tilt:+$('ht').value,up:+$('hu').value,lamp:LP}:null,traced:$('kt').checked,")
open("page_new3.html","w",encoding="utf8").write(s);open("detect/p.js","w",encoding="utf8").write("\n".join(re.findall(r"<script[^>]*>(.*?)</script>",s,re.S)))
