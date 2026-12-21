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
  for(const clip of ["B08","A01","B02",...["A","B"].flatMap(c=>Array.from({length:12},(_,i)=>c+String(i+1).padStart(2,'0'))).filter(k=>!["B08","A01","B02"].includes(k))]){
    await nav("optics.html?clip="+clip+"#17")
    if(clip==="B08"){
      await run(start+`
        verify(el("clip").value==="variedB_7","source");
        verify(el("scores").innerText.includes("27 / 35"),"hint result");
        verify(el("models").innerText.includes("5.58 mm"),"candidate");
        verify(document.body.scrollWidth<=innerWidth,"overflow");
        return el("frame").textContent
      `)
      await shot("desktop96")
      await run(start+`
        click("next");await until(()=>el("viewer").dataset.frame==="18");
        click("prev");await until(()=>el("viewer").dataset.frame==="17");
        click("play");await until(()=>el("viewer").dataset.frame!=="17");click("play");
        verify(el("play").textContent==="播放","pause");
        el("photos").lastChild.click();verify(el("enlarge").open,"detail");click("close");
        click("support");await until(()=>el("photos").innerText.includes("原图"));
        select("rig","123");click("support");await until(()=>el("photos").innerText.includes("旁观"));
        select("layer","hypotheses");await go(19);
        verify(el("models").innerText.includes("未确认"),"hints");
        select("layer","placed");await go(17);verify(el("models").innerText.includes("候选未用"),"isolation");
        for(const mode of ["whole","0","1","tools","tray"]){select("scope",mode);click("form");click("form");click("iso");click("reset")}
        select("layer","observed");click("iso");select("rig","0123");await go(18);return "controls OK"
      `)
      await send("Emulation.setDeviceMetricsOverride",{width:390,height:900,mobile:true,deviceScaleFactor:1})
      await run(start+`
        await wait(120);verify(document.body.scrollWidth<=390,"mobile width "+document.body.scrollWidth);
        verify(el("models").getBoundingClientRect().right<=390,"mobile canvas");return "mobile OK"
      `)
      await shot("mobile96")
      await send("Emulation.clearDeviceMetricsOverride")
    }
    await run(start+`
      click("reset");
      const rigs=["012","123","0123"];
      const records=window.opticalClip.rows;
      let count=0;
      for(let k=1;k<=40;k++){
        await go(k);
        verify(el("photos").children.length===4,"images");
        for(let j=0;j<3;j++){
          const panel=el("models").children[j];
          const chart=panel.querySelector("canvas");
          const data=chart.getContext("2d").getImageData(0,0,chart.width,chart.height).data;
          const c=[0,0];
          for(let p=0;p<data.length;p+=16){
            const r=data[p],g=data[p+1],b=data[p+2];
            if(r>40&&g*1.7<r&&b*1.45<r)c[1]++;
            if(g>18&&r*1.7<g&&b>.39*g&&b<1.05*g)c[0]++;
          }
          const row=records[k-1].rigs[rigs[j]];
          for(const x of row.bodies){
            const ok=x.status==="multiview";
            verify((c[x.body]>2)===ok,"texture "+rigs[j]+" "+x.body+" "+c+" "+ok);
            count+=Number(ok);
          }
        }
      }
      verify(count===Object.values(window.opticalBase.trials[window.opticalClip.key]).reduce((a,b)=>a+b,0),"summary");
      return [window.opticalClip.key,count,"40 frames OK"]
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
