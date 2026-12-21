const cp=require('child_process'),fs=require('fs'),url=require('url'),os=require('os'),path=require('path')
async function main(){
 let profile=fs.mkdtempSync(path.join(os.tmpdir(),'swm-vis-'))
 const child=cp.spawn("google-chrome",["--headless=new","--disable-gpu","--disable-dev-shm-usage","--disable-background-networking","--disable-crash-reporter","--disable-sync","--no-first-run","--no-default-browser-check","--user-data-dir="+profile,"--remote-debugging-pipe","--window-size=1420,1070","about:blank"],{stdio:["ignore","ignore","ignore","pipe","pipe"]})
 let id=0,sessionId,buf="",calls=new Map(),errors=[]
 const send=(method,params={},browser=false)=>new Promise((resolve,reject)=>{
   const key=++id;calls.set(key,{resolve,reject})
   child.stdio[3].write(JSON.stringify({id:key,method,params,sessionId:browser?undefined:sessionId})+"\0")
 })
 child.stdio[4].setEncoding('utf8')
 child.stdio[4].on('data',d=>{
   const packets=(buf+d).split('\0');buf=packets.pop()
   for(const line of packets){
     const p=JSON.parse(line);if(p.method==='Runtime.exceptionThrown')errors.push(p.params.exceptionDetails.text)
     const entry=calls.get(p.id);if(!entry)continue;calls.delete(p.id);if(p.error)entry.reject(p.error);else entry.resolve(p.result)
   }
 })
 try{
  const targets=await send("Target.getTargets")
  const targetId=targets.targetInfos.find(t=>t.type==='page').targetId
  sessionId=(await send("Target.attachToTarget",{targetId,flatten:true})).sessionId
  await send("Page.enable");await send("Runtime.enable")
  const execute=async expression=>{
   const r=await send("Runtime.evaluate",{expression,awaitPromise:true,returnByValue:true})
   if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception.description)
   return r.result.value
  }
  const nav=async file=>{
   const [p,h]=file.split("#")
   await send("Page.navigate",{url:url.pathToFileURL(path.resolve(process.env.REPLAY,p)).href+(h?"#"+h:"")})
   await execute('new Promise(r=>{if(document.readyState==="complete")r(true);else addEventListener("load",()=>r(true))})')
  }
  const shot=async name=>fs.writeFileSync(path.join(process.env.SP,name+".jpg"),Buffer.from((await send("Page.captureScreenshot",{format:'jpeg',quality:94})).data,'base64'))
  const run=async js=>console.log(await execute('(async()=>{const el=x=>document.getElementById(x);'+js+'})()'))
  const current=async key=>{
 const urlpath=url.pathToFileURL(path.join(process.env.REPLAY,"array.html")).href+"?rev=55#"+key
 await send('Page.navigate',{url:urlpath})
 await execute('new Promise(r=>{if(document.readyState==="complete")r(true);else addEventListener("load",()=>r(true))})')
}
await current("AP1/0/1348/photo")
await run(`
const pause=n=>new Promise(r=>setTimeout(r,n));
const wait=async key=>{
 for(let i=0;i<250;i++){
    if(el("loading").hidden&&el("desk").dataset.ready===key)return;
    await pause(16);
 }
 throw Error(el("loading").textContent+" "+location+" "+el("desk").dataset.ready)
}
await wait("AP1/0/1348/photo");
if(el("assess").hidden||!el("score").textContent.includes("92.33%")||el("alternate").href.includes("rev="))throw Error("version")
let checks=[];
for(const [g,n,stop] of [["AP1",5,1615],["MPM1",5,1617],["SB1",2,1679]]){
 for(let j=0;j<n;j++){
    for(let k of [1080,stop]){
      let h=g+"/"+j+"/"+k+"/photo";location.hash=h;await wait(h)
      if(!el("sensor").textContent.includes(k)||!el("movie").href.includes("current/"))throw Error("view")
    }
 }
 for(let s of ["rgb","form","support"]){
    let h=g+"/0/1348/"+s;location.hash=h;await wait(h);
    await el("crop").decode();
    if(!el("crop").src.includes("current/")||!el("pretty").href.includes("/joint/"))throw Error("origin")
    let hit=meshEngine.pick(el("b"),.5,.5);
    if(!hit||hit.frame==null)throw Error("mesh")
 }
 checks.push(el("rows").rows[0].textContent)
}
for(const [g,t,guard] of [["SB1",1579,true],["MPM1",1313,false],["MPM1",1564,false]]){
  let h=g+"/0/"+t+"/photo";
  location.hash=h;await wait(h);
  if(el("reason").hidden===guard)throw Error("state "+g)
  checks.push(el("checked").textContent)
}
el("stale").open=true
return checks
`)
await shot("curr56")
await run(`location.hash="AP1/0/1348/rgb";await new Promise(r=>setTimeout(r,510));return el("score").textContent`)
await shot("model56")
await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1})
await run(`location.hash="SB1/1/1579/photo";await new Promise(r=>setTimeout(r,360));if(document.body.scrollWidth>390)throw Error("overflow "+document.body.scrollWidth);return location.hash`)
await shot("mobile56")
await send('Emulation.clearDeviceMetricsOverride')
await nav("array.html#AP1/0/1348/photo")
await run(`
const ms=n=>new Promise(r=>setTimeout(r,n));
const wait=async key=>{
 for(let i=0;i<200;i++){
   if(el('desk').dataset.ready===key&&el('loading').hidden)return
   await ms(17)
 }
 throw Error("Timeout "+key+" "+el("loading").textContent+' '+el("desk").dataset.ready);
}
const send=(id,val)=>{el(id).value=val;el(id).dispatchEvent(new Event("input"))};
await wait("AP1/0/1348/photo");
if(!el("checked").textContent.includes("1.56°"))throw Error("mismatch");
el("play").click();await ms(850);el("play").click();await ms(50);
if(+el("frame").value<1352)throw Error("play");
el("clip").click();await wait("AP1/1/1241/photo");
let counts=[];
for(const [g,n,last,fail] of [["AP1",5,1615,null],["MPM1",5,1617,1313],["SB1",2,1679,1579]]){
  el("objects").querySelector('[value="'+g+'"]').click();await wait(g+"/0/1080/photo");
  if(el("rows").rows.length!==n)throw Error("row count")
  for(let j=0;j<n;j++){
    el("camera").value=j;el("camera").dispatchEvent(new Event("change"));
    await wait(g+"/"+j+"/1080/photo");
    send("frame",last);await wait(g+"/"+j+"/"+last+"/photo");
    if(el("joint").width!==(j===0?600:448))throw Error("width");
    el("boundary").click();send("alpha",88);
    el("axis").value=1;el("axis").dispatchEvent(new Event("change"));
    send("frame",1080);await wait(g+"/"+j+"/1080/photo");
  }
  if(fail){
    el("reject").click();
    await wait(g+"/"+(n-1)+"/"+fail+"/photo");
    if(el("reason").hidden||el("checked").textContent!=="暂停输出")throw Error("reject");
  }
  for(const mode of ["form","support","rgb"]){
    const key=g+"/0/1348/"+mode;
    location.hash=key;await wait(key)
    const cn=el("b"),r=cn.getBoundingClientRect()
    if(el("classes").hidden!==(mode!=="support"))throw Error("key")
    const xy={clientX:r.x+r.width/2,clientY:r.y+r.height/2,bubbles:true,pointerId:42}
    const hit=meshEngine.pick(cn,.5,.5);
    if(!hit||hit.frame===undefined)throw Error("miss "+key+JSON.stringify(hit));
    el("side").click();await ms(130);el("reset").click();await ms(120);
    if(mode==="rgb"){
      let good=0,bad=0;
      for(let y=0;y<36;y++)for(let x=0;x<36;x++){
        const h=meshEngine.pick(cn,x/36,y/36);
        if(!h||h.frame==null)continue;
        if(h.x<0||h.y<0||h.x>=h.w||h.y>=h.h)bad++;else good++;
      }
      if(good<100||bad)throw Error("invalid uv "+bad+" "+good);
      counts.push(good);
    }
  }
  el("modes").querySelector('[value="photo"]').click();await wait(g+"/0/1348/photo");
}
return counts;
`)
await run(`location.hash="SB1/1/1250/rgb";await new Promise(r=>setTimeout(r,600));return el("desk").dataset.ready`)
const pos=await execute('(()=>{const r=document.getElementById("b").getBoundingClientRect();return {x:r.x+r.width*.5,y:r.y+r.height*.5}})()')
for(const type of ["mousePressed","mouseReleased"])await send("Input.dispatchMouseEvent",{...pos,type,button:"left",clickCount:1})
await run(`await el("crop").decode();if(el("spot").hidden||!el("pick").textContent.includes("面片"))throw Error("click");return el("pick").textContent`)
await shot("picked52")
await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1})
for(const mode of ["photo","support"]){
 await run(`location.hash="MPM1/0/1313/${mode}";await new Promise(r=>setTimeout(r,620));if(document.body.scrollWidth>390||!el("loading").hidden)throw Error("mobile "+document.body.scrollWidth);return location.hash`)
 await shot("mobile52"+mode)
}
await send("Emulation.clearDeviceMetricsOverride")

await nav("results.html#D06");
await run(`
let sampled=[]
const wait=ms=>new Promise(r=>setTimeout(r,ms))
for(let b of document.querySelectorAll(".strip button")){
 b.click();const m=el("movie")
 for(let i=0;i<260;i++){
   if(el('code').textContent.includes(b.value)&&m.readyState>=2&&m.videoWidth>0)break
   await wait(19)
 }
 if(!el("missing").hidden||!el('code').textContent.includes(b.value)||m.readyState<2)throw Error("load "+b.value+" "+(m.error?.message||m.readyState));
 let times=[]
 for(const t of el("chapters").querySelectorAll("button")){
   t.click();await wait(170);m.pause();
   if(m.currentTime>.12+m.duration||!isFinite(m.currentTime))throw Error("seek")
   times.push(+m.currentTime.toFixed(2))
 }
 if(times.at(-1)<m.duration-9)throw Error("chapter "+b.value);
 sampled.push([b.value,m.videoWidth,times])
}
return sampled
`)
await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1})
await run(`location.hash="D42";await new Promise(r=>setTimeout(r,450));if(document.body.scrollWidth>390)throw Error("mobile page");return el("title").textContent`)
await shot("dashmobile52")
await send("Emulation.clearDeviceMetricsOverride")

for(const file of ["index","initial","tracking","verify","watch","fusion","drawer","texture","mesh","results","assembly","station","can","array"]){
  await nav(file+".html")
  await run(`
    const sizes=Array.from(document.querySelectorAll(".head nav a")).map(a=>a.getBoundingClientRect());
    if(sizes.length!==7||sizes.some(t=>t.right>innerWidth+1))throw Error("nav "+location);
    for (const a of sizes)for(const b of sizes)if(a!==b&&Math.min(a.right,b.right)>Math.max(a.left,b.left)&&Math.min(a.bottom,b.bottom)>Math.max(a.top,b.top))throw Error("overlap");
    return [location.pathname.split('/').pop(),document.body.scrollWidth,innerWidth]
  `)
}
  if(errors.length)throw new Error(errors.join(', '))
  console.log("Browser checks passed")
 } finally{
   await send('Browser.close',{},true).catch(()=>{})
   if(child.exitCode===null)await new Promise(r=>child.on('exit',r))
   fs.rmSync(profile,{recursive:true,force:true,maxRetries:2})
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
