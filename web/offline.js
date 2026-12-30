/* Self-contained reference model runtime. MODEL is generated from scikit-learn weights. */
'use strict';
function svmProb(f,M){
  const ks=M.sv.map(v=>{let sum=0;for(let i=0;i<f.length;i++){const d=f[i]-v[i];sum+=d*d}return Math.exp(-M.gamma*sum)});
  const starts=[0];for(const n of M.nSupport)starts.push(starts.at(-1)+n);
  const vote=new Array(10).fill(0), conf=new Array(10).fill(0);let pair=0;
  for(let i=0;i<10;i++)for(let j=i+1;j<10;j++){
    let d=M.intercept[pair++];
    for(let k=starts[i];k<starts[i+1];k++)d+=M.dual[j-1][k]*ks[k];
    for(let k=starts[j];k<starts[j+1];k++)d+=M.dual[i][k]*ks[k];
    vote[d>=0?i:j]++;conf[i]+=d;conf[j]-=d;
  }
  const scores=vote.map((v,i)=>v+conf[i]/(3*(Math.abs(conf[i])+1)));
  const logits=M.calCoef.map((row,i)=>row.reduce((s,w,j)=>s+w*scores[j],M.calIntercept[i]));
  const max=Math.max(...logits),ex=logits.map(v=>Math.exp(v-max)),total=ex.reduce((a,b)=>a+b,0);
  return ex.map(v=>v/total);
}
function med(a){a.sort((x,y)=>x-y);let n=a.length;return n%2?a[(n-1)/2]:(a[n/2-1]+a[n/2])/2}
function readCanvas(canvas){
  const w=canvas.width,h=canvas.height,rgba=canvas.getContext('2d').getImageData(0,0,w,h).data,gray=new Float32Array(w*h);
  for(let i=0;i<gray.length;i++)gray[i]=.299*rgba[i*4]+.587*rgba[i*4+1]+.114*rgba[i*4+2];
  const borders=im=>{const b=[];for(let x=0;x<w;x++){b.push(im[x],im[(h-1)*w+x])}for(let y=0;y<h;y++){b.push(im[y*w],im[y*w+w-1])}return b};
  const invert=med(borders(gray))>127;
  const ink=Float32Array.from(gray,v=>invert?255-v:v),bg=med(borders(ink));
  let peak=0;
  for(let i=0;i<ink.length;i++){ink[i]=Math.max(0,ink[i]-bg);peak=Math.max(peak,ink[i])}
  if(peak<35)return null;
  let x0=w,y0=h,x1=0,y1=0,count=0;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++)if(ink[y*w+x]>Math.max(25,peak*.2)){x0=Math.min(x0,x);y0=Math.min(y0,y);x1=Math.max(x1,x+1);y1=Math.max(y1,y+1);count++}
  if(count<Math.max(3,Math.floor(w*h*.006))||x1-x0<2||y1-y0<3)return null;
  const cw=x1-x0,ch=y1-y0,crop=document.createElement('canvas');crop.width=cw;crop.height=ch;
  const cx=crop.getContext('2d'),data=cx.createImageData(cw,ch);
  for(let y=0;y<ch;y++)for(let x=0;x<cw;x++){const v=ink[(y+y0)*w+x+x0]/peak*255,i=(y*cw+x)*4;data.data[i]=data.data[i+1]=data.data[i+2]=v;data.data[i+3]=255}
  cx.putImageData(data,0,0);
  let scale=25/Math.max(cw,ch),nw=Math.max(1,Math.round(cw*scale)),nh=Math.max(1,Math.round(ch*scale));
  const frame=document.createElement('canvas');frame.width=frame.height=32;const ctx=frame.getContext('2d');ctx.fillStyle='#000';ctx.fillRect(0,0,32,32);ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';ctx.drawImage(crop,Math.floor((32-nw)/2),Math.floor((32-nh)/2),nw,nh);
  const pixels=ctx.getImageData(0,0,32,32).data;let f=[];
  for(let y=0;y<8;y++)for(let x=0;x<8;x++){let total=0;for(let yy=0;yy<4;yy++)for(let xx=0;xx<4;xx++)total+=pixels[((y*4+yy)*32+x*4+xx)*4];f.push(total/(16*255))}
  return f;
}
function loadImage(src){return new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(new Error('Could not read image.'));img.src=src})}
async function scanFeatures(src){
  const im=await loadImage(src);
  if(Math.abs(im.width/im.height-1.6)>.08)throw new Error('Sheet aspect ratio does not match the template. Crop to its edges and straighten it.');
  if(im.width*im.height>16000000)throw new Error('Image dimensions too large.');
  const frame=document.createElement('canvas');frame.width=960;frame.height=600;frame.getContext('2d').drawImage(im,0,0,960,600);
  const rows=[];for(let r=0;r<3;r++){const row=[];for(let c=0;c<7;c++){const canvas=document.createElement('canvas');canvas.width=78;canvas.height=88;canvas.getContext('2d').drawImage(frame,178+c*92+(c>=4?18:0)+7,143+r*125+7,78,88,0,0,78,88);row.push(readCanvas(canvas))}rows.push(row)}return rows
}
async function drawFeatures(rows){
  return Promise.all(rows.map(row=>Promise.all(row.map(async src=>{const im=await loadImage(src);const c=document.createElement('canvas');c.width=im.width;c.height=im.height;c.getContext('2d').drawImage(im,0,0);return readCanvas(c)}))))
}
function infer(rows){
  let result=rows.map((row,r)=>{
    const digits=row.map(f=>{
      if(!f)return {digit:null,confidence:0,alternatives:[]};
      const p=svmProb(f,MODEL),order=p.map((v,i)=>({digit:i,confidence:Math.round(v*10000)/10000})).sort((a,b)=>b.confidence-a.confidence).slice(0,3);
      return {...order[0],alternatives:order}
    });
    const sku=digits.slice(0,4).map(d=>d.digit??'?').join(''),quantity=digits.slice(4).map(d=>d.digit??'?').join('');
    let reasons=[];const confidence=Math.min(...digits.map(d=>d.confidence));
    if((sku+quantity).includes('?'))reasons.push('Missing digit');
    if(confidence<MODEL.threshold)reasons.push('Low-confidence digit');
    if(sku==='0000')reasons.push('Invalid zero SKU');
    return {row:r+1,sku,quantity,confidence,digits,reasons,needs_review:!!reasons.length};
  });
  for(const row of result)if(!row.sku.includes('?')&&result.filter(r=>r.sku===row.sku).length>1){row.reasons.push('Duplicate SKU in sheet');row.needs_review=true}
  return result
}
const offlineDrafts=new Map();let nextKey=0;
let records=[];
try{records=JSON.parse(localStorage.getItem('stockscribe-demo-v1')||'[]');if(!Array.isArray(records))records=[]}catch{}
function save(){try{localStorage.setItem('stockscribe-demo-v1',JSON.stringify(records))}catch{}}
function makeDraft(rows,source){const d={draft_id:'local-'+Date.now()+'-'+(++nextKey),source,rows:infer(rows),threshold:MODEL.threshold};offlineDrafts.set(d.draft_id,d);return d}
function csvQuote(x){return '"'+String(x??'').replace(/"/g,'""')+'"'}
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}
window.offlineAPI=async function(path,method,data){
  if(path==='health')return {status:'ok',model:MODEL.metrics.model,version:'1.0.0'};
  if(path==='metrics')return MODEL.metrics;
  if(path==='sample')return makeDraft(MODEL.sampleFeatures,'sample');
  if(path==='scan')return makeDraft(await scanFeatures(data.image),'uploaded scan');
  if(path==='draw')return makeDraft(await drawFeatures(data.rows),'digital ink');
  if(path==='history')return {records:records.slice(0,300),summary:{records:records.length,sheets:new Set(records.map(r=>r.draft_id)).size,corrected:records.filter(r=>r.changed).length,flagged:records.filter(r=>r.flagged).length}};
  if(path==='confirm'){
    const d=offlineDrafts.get(data.draft_id);if(!d)throw new Error('Draft not found.');
    if(!data.acknowledged||data.rows.length!==3||data.rows.some(r=>!/^\d{4}$/.test(r.sku)||r.sku==='0000'||!/^\d{1,3}$/.test(r.quantity))||new Set(data.rows.map(r=>r.sku)).size!==3)throw new Error('Invalid confirmation.');
    const stamp=new Date().toISOString();
    records.unshift(...data.rows.map(r=>{const p=d.rows[r.row-1];return {draft_id:d.draft_id,row_num:r.row,sku:r.sku,quantity:+r.quantity,original_sku:p.sku,original_quantity:p.quantity,confidence:p.confidence,flagged:+p.needs_review,changed:+(r.sku!==p.sku||r.quantity.padStart(3,'0')!==p.quantity),confirmed_at:stamp,source:d.source}}));offlineDrafts.delete(d.draft_id);save();return {status:'confirmed',records:3,confirmed_at:stamp}
  }
  throw new Error('Unsupported offline action.');
};
window.OFFLINE_SAMPLE=MODEL.sample;
document.querySelector('a[href="/api/template"]').href=MODEL.template;
document.querySelector('a[href="/api/export"]').onclick=e=>{e.preventDefault();let fields=['draft_id','row_num','sku','quantity','original_sku','original_quantity','confidence','flagged','changed','confirmed_at','source'];download('stockscribe-inventory.csv',[fields.join(','),...records.map(r=>fields.map(f=>csvQuote(r[f])).join(','))].join('\n'),'text/csv')};
document.querySelector('a[href="/api/metrics"]').onclick=e=>{e.preventDefault();download('stockscribe-metrics.json',JSON.stringify(MODEL.metrics,null,2),'application/json')};
const docs=document.querySelector('a[href="/docs"]');docs.href='https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html';docs.textContent='Dataset ↗';
document.querySelector('.sidebar-note').textContent='Offline demo · browser storage';
