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

await ev("location.hash='42716'");await c('Page.reload');await w(2500);
await key('k','KeyK',75);await w(300);await say('group');console.log(await ev("[sd.style.display,gx.style.display,fm.textContent,document.querySelectorAll('#g path').length].join(' | ')"));
const set=(k,v)=>ev("(()=>{const e=document.getElementById('"+k+"');e.value="+v+";e.oninput()})()");
await set('h0',1);await set('h1',3);await set('hm',.5);await set('hu',10);await w(300);await shot('g1.png');
const d0=await ev("document.querySelectorAll('#g path')[16].getAttribute('d').slice(0,60)");await set('ht',2);console.log('tilt changes it',d0!==await ev("document.querySelectorAll('#g path')[16].getAttribute('d').slice(0,60)"));
await ev("fy.click()");await w(600);console.log(await ev("fm.textContent"),fs.readFileSync('marks.json','utf8').slice(0,420));
await key('ArrowRight','ArrowRight',39);await w(300);console.log(await ev("h1.value+' '+ht.value+' '+tag.textContent"));
await c('Page.reload');await w(2500);await key('k','KeyK',75);await w(300);console.log('after reload',await ev("tag.textContent+' '+h1.value+' '+hm.value+' '+ht.value+' '+fm.textContent"));
await ev("document.querySelectorAll('#cl button')[0].click()");await w(500);await say('clip1');console.log(fs.readFileSync('live.json','utf8').slice(0,300));
await c('Browser.close');ch.kill();process.exit(0);