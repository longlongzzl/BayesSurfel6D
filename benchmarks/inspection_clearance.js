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
   await send("Page.navigate",{url:url.pathToFileURL(path.resolve(process.env.REPLAY,p.split("?")[0])).href+(p.includes("?")?"?"+p.split("?")[1]:"")+(h?"#"+h:"")})
   await execute('new Promise(r=>{if(document.readyState==="complete")r(true);else addEventListener("load",()=>r(true))})')
  }
  const shot=async name=>fs.writeFileSync(path.join(process.env.SP,name+".jpg"),Buffer.from((await send("Page.captureScreenshot",{format:'jpeg',quality:94})).data,'base64'))
  const run=async js=>console.log(await execute('(async()=>{const el=x=>document.getElementById(x);'+js+'})()'))

  const start=`
    const wait=n=>new Promise(done=>setTimeout(done,n));
    const until=async f=>{for(let i=0;i<250;i++){if(f())return;await wait(20)}throw Error(location+" UI "+el("loading")?.textContent)};
    const btn=(group,key)=>el(group).querySelector('button[value="'+key+'"]');
    const go=async k=>{el("frame").value=k;el("frame").dispatchEvent(new Event("input"));await until(()=>el("count").textContent.startsWith(k+" /"));};
    await until(()=>el("panel")?.dataset.ready);
  `;

  for(const k of [14,10,11,15,...Array.from({length:24},(_,i)=>i).filter(n=>![14,10,11,15].includes(n))]){
    await nav("clearance.html?take="+k+"#side/18");
    await run(start+`
      const id=`+k+`;
      if(+el("take").value!==id||reel.rows.length!==36||el("a3").textContent!=="90.13%")throw Error("summary");
      if(id===11){await go(28);if(!el("position0").textContent.includes("-1.306 → 0.000"))throw Error("gap")}
      const select=async mode=>{btn("modes",mode).click();await until(()=>el("panel").dataset.ready.startsWith(mode+"/"))};
      await select("compare");
      for(const k of [1,12,13,18,24,25,36])await go(k);
      await select("wipe");
      el("split").value=29;el("split").dispatchEvent(new Event("input"));
      if(!el("left").style.clipPath.includes("71%"))throw Error("wipe");
      await select("bound");await go(17);
      if(!el("lhs").textContent.includes("固定"))throw Error("control");
      await select("hint");
      if(id===10){
        const data=c=>el(c).getContext("2d").getImageData(0,0,822,594).data;
        const a=data("left"),b=data("right");
        if(!el("badge0").textContent.includes("候选")||el("badge1").dataset.status!=="hint"||!a.some((v,k)=>v!==b[k]))throw Error("missing variant");
      }
      await select("correct");await select("side");
      if(el("section").hidden||!el("plane0").textContent)throw Error("side view");
      const missing=reel.rows.find(r=>r.checks.some(x=>x.level==="none"));
      if(missing){
        await go(missing.index+1);const j=missing.checks.findIndex(x=>x.level==="none");
        if(el("plane"+j).textContent!=="未定位")throw Error("filled hidden");
        await select("model");btn("components",4+j).click();await wait(55);
        if(el("notSeen").hidden)throw Error("hidden object drawn");
        btn("components",0).click();await wait(55);if(!el("notSeen").hidden)throw Error("missing tray");
      }
      return [reel.key,reel.rows.length,el("count").textContent]
    `);
    if(k!==14)continue;
    await run(start+`
      btn("modes","model").click();await until(()=>el("panel").dataset.ready.startsWith("model/"));
      for(const b of el("components").children){b.click();await wait(45)}
      for(const coat of ["measured","evidence","form","picture"]){
        btn("coats",coat).click();await until(()=>el("panel").dataset.ready.endsWith("/"+coat));
      }
      btn("components",0).click();await wait(140);el("plus").click();el("home").click();
      await go(7);el("play").click();await wait(640);el("play").click();
      if(+el("frame").value<=8)throw Error("playback");
      return el("panel").dataset.ready
    `);
    await shot("drawerModel84");
    await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1});
    for(const page of ["side","model","compare","hint","wipe","bound","correct"]){
      await run(start+`
        btn("modes","`+page+`").click();await until(()=>el("panel").dataset.ready.startsWith("`+page+`/"));
        if(document.body.scrollWidth>390||document.querySelector(".screen").getBoundingClientRect().right>390)throw Error("mobile overflow");
        return [el("panel").dataset.ready,document.body.scrollWidth]
      `);
      if(page==="side")await shot("drawerMobile84");
    }
    await send("Emulation.clearDeviceMetricsOverride");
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
