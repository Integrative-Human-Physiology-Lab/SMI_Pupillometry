import {spawn} from 'child_process';import fs from 'fs';
const ch=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',['--headless=new','--remote-debugging-port=9333','--user-data-dir='+process.cwd().replace(/\\/g,'/')+'/_prof','--window-size=1600,950','http://127.0.0.1:8766/'],{stdio:'ignore'});
const w=t=>new Promise(r=>setTimeout(r,t));let u;for(let i=0;i<40&&!u;i++){await w(300);try{u=(await(await fetch('http://127.0.0.1:9333/json')).json()).find(q=>q.type==='page')?.webSocketDebuggerUrl}catch{}}
const ws=new WebSocket(u);await new Promise(r=>ws.onopen=r);let n=0;const W={};ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.id)W[m.id](m)};
const c=(method,params={})=>new Promise(r=>{W[++n]=r;ws.send(JSON.stringify({id:n,method,params}))});await c('Runtime.enable');await w(3500);

const ev=async e=>{const r=(await c('Runtime.evaluate',{expression:e,returnByValue:true}));if(r.result.exceptionDetails)console.log('ERR',e.slice(0,60),r.result.exceptionDetails.exception?.description);return r.result.result.value};
const o={};await ev("if(!document.getElementById('kt').checked)document.getElementById('kt').click()");for(let g=42609;g<=42650;g++){await ev('X.go('+g+')');await w(60);o[g]={state:await ev('X.st()'),l:await ev('X.tr()')}}
fs.writeFileSync('trid.json',JSON.stringify(o));await ev('X.go(42639)');await w(700);
for(const t of['keyDown','keyUp'])await c('Input.dispatchKeyEvent',{type:t,key:'t',code:'KeyT',windowsVirtualKeyCode:84});await w(900);
fs.writeFileSync('gT.png',Buffer.from((await c('Page.captureScreenshot',{format:'png'})).result.data,'base64'));ch.kill();process.exit(0)
