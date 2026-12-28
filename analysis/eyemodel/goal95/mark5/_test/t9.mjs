import {spawn} from 'child_process';import fs from 'fs';
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port=9333','--user-data-dir='+process.cwd().replace(/\\/g,'/')+'/_prof','--window-size=1600,950','http://127.0.0.1:8766/'],{stdio:'ignore'});
const w=t=>new Promise(r=>setTimeout(r,t));let u;for(let i=0;i<40&&!u;i++){await w(300);try{u=(await(await fetch('http://127.0.0.1:9333/json')).json()).find(q=>q.type==='page')?.webSocketDebuggerUrl}catch{}}
const ws=new WebSocket(u);await new Promise(r=>ws.onopen=r);let n=0;const W={};ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id)W[m.id](m);else if(/exception|entryAdded/i.test(m.method))console.log('ERR',JSON.stringify(m.params).slice(0,500))};
const c=(method,params={})=>new Promise(r=>{W[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});await c('Runtime.enable');await c('Log.enable');await w(1500);
const ev=async e=>(await c('Runtime.evaluate',{expression:e,returnByValue:true})).result.result.value;
const ms=(type,x,y,b='left')=>c('Input.dispatchMouseEvent',{type,x,y,button:type==='mouseMoved'?'none':b,buttons:type==='mouseReleased'?0:b==='left'?1:2,clickCount:1});
const stroke=async(P,b)=>{await ms('mousePressed',...P[0],b);for(let i=1;i<P.length;i++)for(let j=1;j<=8;j++)await c('Input.dispatchMouseEvent',{type:'mouseMoved',x:P[i-1][0]+(P[i][0]-P[i-1][0])*j/8,y:P[i-1][1]+(P[i][1]-P[i-1][1])*j/8,buttons:b==='right'?2:1});await ms('mouseReleased',...P.at(-1),b);await w(120)};
const key=async(k,code,vk,mod=0)=>{for(const type of['keyDown','keyUp'])await c('Input.dispatchKeyEvent',{type,key:k,code,windowsVirtualKeyCode:vk,modifiers:mod});await w(120)};
const say=async t=>console.log(t,'|',await ev("document.getElementById('tag').textContent+' | '+say.textContent+' | '+st.textContent+' | '+[...document.querySelectorAll('#list button')].map(b=>b.innerText.replace(/\\n/g,' ')).join(' ; ')+' | paths '+document.querySelectorAll('#g path').length"));
const shot=async f=>fs.writeFileSync(f,Buffer.from((await c('Page.captureScreenshot',{format:'png'})).result.data,'base64'));

await ev("localStorage.clear();location.hash='42720'");await c('Page.reload');await w(2500);
await key('k','KeyK',75);await w(300);console.log('yellow',await ev("document.querySelectorAll('#g path[stroke=\"#ffd83c\"]').length+' out '+[h0.value,h1.value,hm.value,ht.value,hu.value]"));
await ev("kt.click()");await w(300);const P=JSON.parse(await ev("JSON.stringify((()=>{const T=[...document.querySelectorAll('#g path[stroke=\"#ffa03c\"]')],e=T[8],q=e.getPointAtLength(e.getTotalLength()*.4),m=e.getScreenCTM();return[q.x*m.a+m.e,q.y*m.d+m.f]})())"));await stroke([P,P]);await w(200);console.log(await ev("tn.textContent+' | '+gout.textContent+' '+gout.hidden"));
await ev("gout.click()");await w(200);console.log(await ev("gout.textContent+' '+localStorage.clumpOut"));await ev("h1.value=4;h1.dispatchEvent(new Event('input',{bubbles:true}))");await key('k','KeyK',75);await w(300);console.log(await ev("document.querySelectorAll('#g path[stroke=\"#ffd83c\"]').length"));
await c('Page.reload');await w(2500);await key('k','KeyK',75);console.log('reload',await ev("h1.value+' '+document.querySelectorAll('#g path[stroke=\"#ffd83c\"]').length"));await ev("localStorage.clear()");
await c('Browser.close');ch.kill();process.exit(0);