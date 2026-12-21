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
    const until=async f=>{for(let i=0;i<600;i++){if(!el("fault").hidden)throw Error(el("fault").textContent);if(f())return;await wait(6)}throw Error("timeout "+location)};
    const click=id=>el(id).click();
    const select=(id,value)=>{el(id).value=value;el(id).dispatchEvent(new Event("change"))};
    const go=async k=>{
      el("time").value=k;el("time").dispatchEvent(new Event("input"));
      await until(()=>el("viewer").dataset.frame===String(k));
    };
    const verify=(expr,msg)=>{if(!expr)throw Error(msg+" "+location)};
    await until(()=>el("viewer")?.dataset.frame);
  `
  const dir=path.join(process.env.SP,"comparison96")
  fs.mkdirSync(dir,{recursive:true})
  const crypto=require("crypto")
  const hash=x=>crypto.createHash("sha256").update(x).digest("hex")
  for(const clip of ["B10","B01","B08","B06","A01","B02"]){
    await nav("optics.html?clip="+clip+"#1")
    const key=await execute('(async()=>{const el=x=>document.getElementById(x);'+start+`
      for(const cv of document.querySelectorAll("#models canvas")){
        cv.style.width="602px";cv.style.height="388px"
      }
      if("${clip}"==="B10")select("scope","whole");
      if("${clip}"==="A01")select("layer","placed");
      if(["B01","B06","A01"].includes("${clip}"))click("reset");else click("iso");
      await go(2);
      return window.opticalClip.key
    })()`)
    const inputs=["models/optics/"+key+".js","optics.js","mesh_engine.js","optics.html","models/optics/calibration.js"]
    const index={inputs:Object.fromEntries(inputs.map(file=>[file,hash(fs.readFileSync(path.resolve(process.env.REPLAY,file)))])),frames:[]}
    for(let i=0;i<40;i++){
      const cells=await execute('(async()=>{const el=x=>document.getElementById(x);'+start+`
        await go(${i+1});
        const group=sel=>[...document.querySelectorAll(sel)].map(c=>c.toDataURL("image/png").split(",")[1]);
        return [...group("#photos canvas"),...group("#models canvas")]
      })()`)
      if(cells.length!==7)throw Error("incomplete capture")
      const digests=cells.map((code,j)=>{
        const pixels=Buffer.from(code,"base64")
        fs.writeFileSync(path.join(dir,clip+"_"+i+"_"+j+".png"),pixels)
        return hash(pixels)
      })
      index.frames.push(digests)
    }
    fs.writeFileSync(path.join(dir,clip+".json"),JSON.stringify(index))
    console.log("captured",clip,key,index.frames.length)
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
