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

  await nav("day.html")
  const list=await execute("Array.from(document.querySelectorAll('a'),a=>a.href)")
  for(const item of list){
    const file=url.fileURLToPath(item)
    if(!fs.statSync(file).size)throw Error(file)
  }
  for(const width of [1440,860,390,320]){
    await send("Emulation.setDeviceMetricsOverride",{width,height:980,deviceScaleFactor:1,mobile:width<700})
    const info=await execute('({w:document.body.scrollWidth,h:document.body.scrollHeight,n:[...document.images].filter(i=>i.complete&&i.naturalWidth>10).length,t:document.querySelectorAll("table").length})')
    console.log(width,info)
    if(info.w>width||info.n!==3||info.t!==3)throw Error("layout")
    if(width===1440||width===390)await shot("day_"+width)
  }
  const links=["mesh.html#hand4","array.html?rev=55#AP1/0/1348/rgb","optics.html?clip=B08#17","gravity.html?take=2#side/66","can.html#compare/178"]
  for(const t of links){
    await nav(t)
    await execute("new Promise(done=>setTimeout(done,680))")
    console.log(t,await execute("document.title+' '+location.hash+' '+document.querySelectorAll('canvas').length"))
    if(await execute('!!(document.getElementById("fault")&&!document.getElementById("fault").hidden)'))throw Error(t)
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
