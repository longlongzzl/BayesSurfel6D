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
  for(const h of [2,0,1,3,4,5]){
    await nav("gravity.html?take="+h+"#side/66");
    await run(start+`
      if(!el("gradient0").textContent.includes("8.032")||!el("gradient1").textContent.includes("33.40"))throw Error("slope");
      if(+el("take").value!==`+h+`||reel.rows.length!==136)throw Error("take");
      const m=el("current").textContent;
      if(+el("take").value===2){
        if(!m.includes("尚未检出"))throw Error(m);
        await go(67);if(!el("current").textContent.includes("10 ms"))throw Error("onset");
        await go(66);
      }
      if(+el("take").value===3){
        await go(21);if(!el("current").textContent.includes("侧壁"))throw Error("resolved candidate");
      }
      if(+el("take").value===4){
        if(![0,1].every(j=>el("position"+j).textContent.includes("槽外")))throw Error("occluded control");
      }
      return [reel.key,el("gradient0").textContent,el("current").textContent]
    `);
    if([2,4].includes(h))await shot("sideGravity"+h);
    await run(start+`
      for(const k of ["compare","wipe","depth"]){
        btn("modes",k).click();await until(()=>el("panel").dataset.ready.startsWith(k+"/"));
        if(k==="wipe"){
          el("split").value=37;el("split").dispatchEvent(new Event("input"));
          if(!el("left").style.clipPath.includes("63%"))throw Error("wipe");
        }
      }
      for(const n of [1,13,25,37,49,61,73,85,97,109,121,133,136])await go(n);
      if(el("ba").textContent!=="97.59%"||el("fa").textContent!=="98.44%")throw Error("aggregate");
      await go(63);el("play").click();await wait(510);el("play").click();
      if(+el("frame").value<66)throw Error("play");
      return [reel.key,el("desc0").textContent,el("count").textContent]
    `);
    if(h!==2)continue;
    await run(start+`
      btn("modes","model").click();await until(()=>el("panel").dataset.ready.startsWith("model/"));
      const base=meshEngine.render;let checked=0;
      meshEngine.render=function(canvas,m,...a){
        const offset=(m.f.byteOffset-m.whole.byteOffset)/m.f.BYTES_PER_ELEMENT;
        if(m.uv.length!==m.f.length*2||m.uv.byteOffset!==offset*2*m.uv.BYTES_PER_ELEMENT)throw Error("UV offset "+offset);
        checked++;return base(canvas,m,...a)
      };
      const buttons=[...el("components").children];
      for(const b of buttons){b.click();await wait(28)}
      await until(()=>checked>=9);
      const means=[];
      for(const k of ["evidence","measured","form","diffuse","picture"]){
        btn("coats",k).click();await until(()=>el("panel").dataset.ready.endsWith("/"+k));
        const c=el("stage3d"),g=c.getContext("2d"),v=g.getImageData(0,0,c.width,c.height).data;
        let red=0;
        for(let j=0;j<v.length;j+=4)if(v[j]>v[j+1]+22&&v[j]>v[j+2]+22)red++;
        if((k==="picture"||k==="diffuse"||k==="measured")&&red<1000)throw Error("no red surface");
        means.push(red);
      }
      btn("components",-1).click();await wait(150);
      return [checked,means]
    `);
    await shot("modelGravity");
    await send("Emulation.setDeviceMetricsOverride",{width:390,height:910,mobile:true,deviceScaleFactor:1});
    for(const k of ["side","model","compare","depth","wipe"]){
      await run(start+`
        btn("modes","`+k+`").click();await until(()=>el("panel").dataset.ready.startsWith("`+k+`/"));
        if(document.body.scrollWidth>390||document.querySelector(".screen").getBoundingClientRect().right>390)throw Error("mobile width "+document.body.scrollWidth);
        return [el("panel").dataset.ready,document.body.scrollWidth]
      `);
      if(k!=="depth")await shot("mobileGravity"+k);
    }
    await send("Emulation.clearDeviceMetricsOverride");
  }
  await nav("results.html#D39");
  await run(`
    const v=el("movie");
    if(!v.src.endsWith("D39-gravity.mp4")||!el("frame").href.includes("gravity.html"))throw Error("legacy linked");
    return [v.currentSrc,v.duration,el("chapters").textContent]
  `);
  await shot("homeGravity");
  if(errors.length)throw new Error(errors.join(', '))
  console.log("Browser checks passed")
 } finally{
   await send('Browser.close',{},true).catch(()=>{})
   if(child.exitCode===null)await new Promise(r=>child.on('exit',r))
   fs.rmSync(profile,{recursive:true,force:true,maxRetries:2})
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
