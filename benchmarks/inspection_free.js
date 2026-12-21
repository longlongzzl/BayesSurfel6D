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
  for(const file of ["assembly.html","station.html","loose.html","loose.html?case=D39"]) {
  const modern=file.startsWith("loose");
  const channel=file.includes("39")||file.startsWith("station");
  const seq=modern?(channel?"Balls":"Pens"):(channel?"LegacyBalls":"LegacyPens");
  await nav(file+"#model/66/picture");
  const start=`
    const wait=n=>new Promise(done=>setTimeout(done,n));
    const until=async f=>{for(let i=0;i<250;i++){if(f())return;await wait(20)}throw Error(location+" UI "+el("loading")?.textContent)};
    const btn=(group,key)=>el(group).querySelector('button[value="'+key+'"]');
    const go=async k=>{el("frame").value=k;el("frame").dispatchEvent(new Event("input"));await until(()=>el("count").textContent.startsWith(k+" /"));};
    await until(()=>el("panel")?.dataset.ready);
  `;
  await run(start+`
    const base=meshEngine.render;
    let checked=0;
    meshEngine.render=function(canvas,m,...args){
      const offset=(m.f.byteOffset-m.whole.byteOffset)/m.f.BYTES_PER_ELEMENT;
      if(m.uv.length!==m.f.length*2||m.uv.byteOffset!==offset*2*m.uv.BYTES_PER_ELEMENT)throw Error("UV shift "+offset);
      if(m.sources.length*3!==m.f.length||m.support.length!==m.sources.length)throw Error("metadata");
      checked++;return base(canvas,m,...args)
    };
    const buttons=[...el("components").children];
    for(const b of buttons){b.click();await wait(25)}
    await until(()=>checked>=buttons.length);
    const c=el("stage3d"),g=c.getContext("2d"),v=g.getImageData(0,0,c.width,c.height).data;
    let red=0;
    for(let j=0;j<v.length;j+=4)if(v[j]>v[j+1]+22&&v[j]>v[j+2]+22)red++;
    if(red<1000)throw Error("red object lost "+red);
    return [buttons.length,checked,red]
  `);
  await shot("single"+seq);
  if(!modern)continue;
  await run(start+`
    const isBall=reel.kind==="station";
    await go(isBall?136:89);
    if(el("notSeen").hidden||el("value1").textContent!=="未输出")throw Error("missing object");
    await go(isBall?144:100);
    if(!el("notSeen").hidden||el("value1").textContent==="未输出")throw Error("missing recovery");
    btn("components",-1).click();
    for(const k of ["evidence","measured","form","picture"]){
      btn("coats",k).click();await until(()=>el("panel").dataset.ready.endsWith("/"+k));
    }
    for(const k of ["compare","wipe","bound"]){
      btn("modes",k).click();await until(()=>el("panel").dataset.ready.startsWith(k+"/"));
      if(k==="wipe"){
        el("split").value=37;el("split").dispatchEvent(new Event("input"));
        if(!el("left").style.clipPath.includes("63%"))throw Error("wipe");
      }
    }
    await go(89);
    if(el("lhs").textContent.indexOf("假设")<0||el("rhs").textContent!=="独立定位")throw Error("labels");
    return [el("lhs").textContent,el("bc").textContent,el("fc").textContent]
  `);
  await shot("control"+seq);
  await run(start+`
    for(const n of [1,13,25,37,49,61,73,85,97,109,121,133,145,157,169,181,192])await go(n);
    await go(70);el("play").click();await wait(530);el("play").click();
    if(+el("frame").value<72)throw Error("play");
    return [reel.kind,reel.rows.length,el("count").textContent]
  `);
  await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1});
  await run(start+`
    btn("modes","compare").click();await until(()=>el("panel").dataset.ready.startsWith("compare/"));
    if(document.body.scrollWidth>390)throw Error("mobile width "+document.body.scrollWidth);
    return [document.body.scrollWidth,innerWidth]
  `);
  await shot("mobile"+seq);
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
