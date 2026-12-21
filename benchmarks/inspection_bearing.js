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

  await nav("bearing.html#rgb/180/5/joint")
  const init=`
    const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
    const assert=(ok,msg)=>{if(!ok)throw Error(msg)};
    const until=async wanted=>{
      for(let i=0;i<350;i++){
        if(!el("failure").hidden)throw Error(el("failure").textContent)
        if(document.body.dataset.ready===wanted)return;
        await wait(15)
      }
      throw Error(wanted+" timed out "+document.body.dataset.ready);
    };
    const change=async h=>{location.hash=h;await until("#"+h)};
    const click=(id,v)=>v?Array.from(el(id).children).find(b=>b.value===v).click():el(id).click();
    const check=c=>{
      const ctx=c.getContext("2d"),w=c.width,h=c.height,p=ctx.getImageData(0,0,w,h).data;
      let n=0;for(let i=0;i<p.length;i+=4*37)n+=p[i+3]>0&&p[i]>110&&p[i+1]<p[i]*.83;
      return n;
    };
  `
  await run(init+`
    await until("#rgb/180/5/joint");
    assert(el("inputs").children.length===3,"sensors");
    assert(+el("past").textContent>+el("now").textContent,"score");
    return [el("tag").value,el("past").textContent,el("now").textContent,document.body.scrollWidth]
  `)
  await shot("bearing104")
  await run(init+`
    click("scale","2");click("variant","static");await until("#rgb/180/5/static");
    click("variant","light");await until("#rgb/180/5/light");
    click("variant","joint");await until("#rgb/180/5/joint");
    click("mode","error");await until("#error/180/5/joint");
    click("scale","1");
  `)
  await shot("bearing104error")
  await run(init+`
    click("mode","mesh");await until("#mesh/180/5/static");
    assert(check(el("solid"))>50,"texture absent");
    for(const q of ["picture","measured","form","evidence"]){
      click("source",q);await until("#mesh/180/5/"+q);
      assert(el("save").href.endsWith((q==="form"?"static":q)+".glb"),"download");
    }
    click("plus");click("out");click("home");
  `)
  await shot("bearing104mesh")
  await run(init+`
    click("mode","conflict");await until("#conflict/1");
    assert(el("verdict").textContent.includes("漏判")&&el("cases").children.length===10,"audit misses")
  `)
  await shot("bearing104issue")
  await run(init+`
    for(let i=2;i<=10;i++){
      click("followingCase");await until("#conflict/"+i);
      assert(el("verdict").textContent.includes("拒绝"),"audit rejects");
    }
    await change("rgb/107/4/joint");
    assert(el("now").textContent==="无共视","hidden view");
    click("camera","5");await until("#rgb/107/5/joint");
    click("back");await until("#rgb/106/5/joint");
    click("next");await until("#rgb/107/5/joint");
    click("play");await wait(730);click("play");await wait(200);
    assert(+el("seek").value>107,"playback");
    await change("rgb/107/5/joint");
    return el("decision").textContent;
  `)
  await shot("bearing104small")
  for(const width of [930,390,320]){
    await send("Emulation.setDeviceMetricsOverride",{width,height:1060,deviceScaleFactor:1,mobile:width<700})
    await run(init+'await wait(170);assert(document.body.scrollWidth<=innerWidth,"overflow "+document.body.scrollWidth+" "+innerWidth); return [innerWidth,el("panels").clientWidth]')
    if(width===390)await shot("bearing104phone")
  }
  await run(init+`
    let n=0;
    for(const [cam,k] of [["4",129],["5",160]]){
      let visible=0;
      await change("rgb/81/"+cam+"/joint");
      for(let i=0;i<160;i++){
        if(i!==0){
          el("seek").value=i+81;el("seek").dispatchEvent(new Event("input"));
          await until("#rgb/"+(i+81)+"/"+cam+"/joint");
        }
        const v=bearingSeries.rows[i].views[cam],c=el("fit");
        assert(el("tag").value===(81+i)+" / 240","frame mismatch");
        assert(check(c)>4,"missing fit "+i);
        const value=v.n?(v.score.joint[0]/v.n).toFixed(2):"无共视";
        assert(value===el("now").textContent,"score mismatch");
        visible+=+(v.n>0);n++;
      }
      assert(visible===k,"visibility count");
    }
    return n;
  `)
  if(errors.length)throw new Error(errors.join(', '))
  console.log("Browser checks passed")
 } finally{
   await send('Browser.close',{},true).catch(()=>{})
   if(child.exitCode===null)await new Promise(r=>child.on('exit',r))
   fs.rmSync(profile,{recursive:true,force:true,maxRetries:2})
 }
}
main().catch(e=>{console.error(e);process.exitCode=1})
