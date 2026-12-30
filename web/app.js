'use strict';
const $=id=>document.getElementById(id);
let draft=null, upload=null, source=null, metrics=null, selected=null, busy=false;
const pct=x=>x==null?'N/A':(x*100).toFixed(1)+'%';
const escapeHTML=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path,method='GET',data){
  if(window.offlineAPI)return window.offlineAPI(path,method,data);
  const options={method};
  if(data!==undefined){options.headers={'Content-Type':'application/json'};options.body=JSON.stringify(data)}
  const res=await fetch('/api/'+path,options);
  if(!res.ok){const j=await res.json().catch(()=>({}));throw new Error(typeof j.detail==='string'?j.detail:'Request failed. Check the input.')}
  return res.json()
}
function setMessage(id,message='',error=false){$(id).textContent=message;$(id).className='message'+(error?' error':'')}
function showView(view){
  document.querySelectorAll('.page').forEach(x=>x.hidden=x.id!==view);
  document.querySelectorAll('.nav').forEach(x=>x.classList.toggle('active',x.dataset.view===view));
  $('crumb').textContent={capture:'Scan & capture',review:'Review queue',history:'Inventory records',lab:'Model evaluation'}[view];
  if(view==='history')refreshHistory();
  if(view==='review'){ $('emptyReview').hidden=!!draft;$('reviewBody').hidden=!draft}
  window.scrollTo({top:0,behavior:'instant'})
}
document.querySelectorAll('[data-view]').forEach(x=>x.onclick=()=>showView(x.dataset.view));
document.querySelectorAll('[data-go]').forEach(x=>x.onclick=()=>showView(x.dataset.go));
$('backCapture').onclick=()=>showView('capture');
document.querySelectorAll('.tab').forEach(x=>x.onclick=()=>{
  document.querySelectorAll('.tab').forEach(y=>y.classList.toggle('active',x===y));
  $('uploadMode').hidden=x.dataset.mode!=='upload';$('drawMode').hidden=x.dataset.mode!=='draw';
  setMessage('captureMessage')
});
function readFile(file){
  if(!file)return;
  if(file.size>9*1024*1024||!['image/png','image/jpeg','image/webp'].includes(file.type)){setMessage('captureMessage','Choose a PNG, JPEG or WebP image under 9 MB.',true);return}
  const reader=new FileReader();
  reader.onload=()=>{upload=reader.result;$('previewImg').src=upload;$('filename').textContent=file.name;$('dropzone').hidden=true;$('preview').hidden=false;$('classify').disabled=false;setMessage('captureMessage')};
  reader.onerror=()=>setMessage('captureMessage','Unable to read the selected file.',true);
  reader.readAsDataURL(file)
}
$('browse').onclick=e=>{e.stopPropagation();$('file').click()};
$('dropzone').onclick=()=> $('file').click();
$('dropzone').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('file').click()}};
$('file').onchange=()=>readFile($('file').files[0]);
['dragenter','dragover'].forEach(name=>$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.add('drag')}));
['dragleave','drop'].forEach(name=>$('dropzone').addEventListener(name,e=>{e.preventDefault();$('dropzone').classList.remove('drag')}));
$('dropzone').addEventListener('drop',e=>readFile(e.dataTransfer.files[0]));
$('removeFile').onclick=()=>{upload=null;$('file').value='';$('preview').hidden=true;$('dropzone').hidden=false;$('classify').disabled=true};
function initCanvas(){
  const grid=$('inkGrid');
  grid.innerHTML='<div class="ink-label">SKU / 4 DIGITS</div><div class="ink-label qty">COUNT / 3 DIGITS</div>';
  for(let r=0;r<3;r++){
    const label=document.createElement('div');label.className='ink-row-label';label.textContent='Item '+(r+1);grid.append(label);
    for(let c=0;c<7;c++){
      const canvas=document.createElement('canvas');canvas.width=112;canvas.height=112;canvas.className='cell';canvas.title='Item '+(r+1)+', digit '+(c+1);canvas.setAttribute('aria-label',canvas.title);canvas.dataset.row=r;grid.append(canvas);
      const ctx=canvas.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,112,112);ctx.strokeStyle='#182c3c';ctx.lineWidth=10;ctx.lineCap='round';ctx.lineJoin='round';let drawing=false;
      function pos(e){const a=canvas.getBoundingClientRect();return [(e.clientX-a.left)*112/a.width,(e.clientY-a.top)*112/a.height]}
      canvas.onpointerdown=e=>{e.preventDefault();if(selected)selected.classList.remove('selected');selected=canvas;canvas.classList.add('selected');canvas.setPointerCapture(e.pointerId);drawing=true;const [x,y]=pos(e);ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+.1,y+.1);ctx.stroke()};
      canvas.onpointermove=e=>{if(drawing){ctx.lineTo(...pos(e));ctx.stroke()}};
      canvas.onpointerup=canvas.onpointercancel=()=>drawing=false;
    }
  }
}
function clearCanvas(c){const ctx=c.getContext('2d');ctx.fillStyle='white';ctx.fillRect(0,0,112,112)}
initCanvas();
$('clearCell').onclick=()=>{if(selected)clearCanvas(selected)};
$('clearAll').onclick=()=>document.querySelectorAll('.cell').forEach(clearCanvas);
function drawingData(){return Array.from({length:3},(_,r)=>Array.from(document.querySelectorAll('.cell[data-row="'+r+'"]'),c=>c.toDataURL('image/png')))}
async function capture(path,data,src){
  if(busy)return;
  if(draft&&!confirm('Replace the current unconfirmed draft?'))return;
  busy=true;['sample','classify','recognizeDraw'].forEach(id=>$(id).disabled=true);setMessage('captureMessage','Recognizing handwritten digits…');
  try{draft=await api(path,'POST',data);source=src;$('queueCount').textContent=1;renderReview();showView('review');setMessage('captureMessage')}
  catch(e){setMessage('captureMessage',e.message,true)}
  finally{busy=false;$('sample').disabled=false;$('classify').disabled=!upload;$('recognizeDraw').disabled=false}
}
$('sample').onclick=()=>capture('sample',undefined,window.OFFLINE_SAMPLE||'/api/sample-image');
$('classify').onclick=()=>{if(upload)capture('scan',{image:upload},upload)};
$('recognizeDraw').onclick=()=>{const rows=drawingData();capture('draw',{rows},rows)};
function renderReview(){
  $('sourceLabel').textContent=draft.source;
  const preview=$('sourcePreview');preview.replaceChildren();
  if(Array.isArray(source)){const grid=document.createElement('div');grid.className='drawing-preview';source.flat().forEach(s=>{const img=new Image();img.src=s;img.alt='Digit cell';grid.append(img)});preview.append(grid)}
  else{const img=new Image();img.src=source;img.alt='Captured inventory source';preview.append(img)}
  $('reviewFlagged').textContent=draft.rows.filter(r=>r.needs_review).length+' / 3';
  $('reviewConfidence').textContent=pct(draft.rows.reduce((s,r)=>s+r.confidence,0)/3);
  $('reviewRows').innerHTML=draft.rows.map(r=>`
    <div class="review-card" data-row="${r.row}">
      <div class="review-row-header"><span>Item ${String(r.row).padStart(2,'0')}</span><span class="status ${r.needs_review?'warn':''}">${r.needs_review?'Needs attention':'No flag'} · ${pct(r.confidence)}</span></div>
      ${r.reasons.length?`<p class="reason">${r.reasons.map(escapeHTML).join(' · ')}</p>`:''}
      <div class="row-controls"><label>SKU code<input class="sku" inputmode="numeric" maxlength="4" value="${escapeHTML((r.sku.includes('?')?'':r.sku))}"></label><label>Quantity<input class="qty" inputmode="numeric" maxlength="3" value="${escapeHTML((r.quantity.includes('?')?'':r.quantity))}"></label>
      <div><div class="digit-strip">${r.digits.map((d,i)=>`<button class="digit ${d.confidence<draft.threshold?'warn':''}" data-row="${r.row}" data-digit="${i}" aria-label="Digit ${i+1}, ${d.digit??'missing'}, confidence ${pct(d.confidence)}">${d.digit??'?'}<small>${pct(d.confidence)}</small></button>`).join('')}</div><div class="alternatives" id="alt${r.row}">Click a digit for alternatives.</div></div></div>
    </div>`).join('');
  document.querySelectorAll('.digit').forEach(b=>b.onclick=()=>{const d=draft.rows[+b.dataset.row-1].digits[+b.dataset.digit];$('alt'+b.dataset.row).textContent=d.alternatives.length?'Top alternatives: '+d.alternatives.map(x=>x.digit+' ('+pct(x.confidence)+')').join(' · '):'No valid ink detected.'});
  document.querySelectorAll('.review-card input').forEach(x=>x.oninput=()=>{x.value=x.value.replace(/[^0-9]/g,'');$('ack').checked=false;validateReview()});
  $('ack').checked=false;validateReview();setMessage('reviewMessage')
}
function getCorrections(){return Array.from(document.querySelectorAll('.review-card'),el=>({row:+el.dataset.row,sku:el.querySelector('.sku').value,quantity:el.querySelector('.qty').value}))}
function validateReview(){const rows=getCorrections();$('confirm').disabled=!$('ack').checked||rows.length!==3||!rows.every(r=>/^\d{4}$/.test(r.sku)&&r.sku!=='0000'&&/^\d{1,3}$/.test(r.quantity))||new Set(rows.map(r=>r.sku)).size!==3}
$('ack').onchange=validateReview;
$('confirm').onclick=async()=>{
  $('confirm').disabled=true;setMessage('reviewMessage','Saving verified records…');
  try{await api('confirm','POST',{draft_id:draft.draft_id,rows:getCorrections(),acknowledged:$('ack').checked});draft=null;$('queueCount').textContent=0;showView('history');refreshHistory()}
  catch(e){setMessage('reviewMessage',e.message,true);validateReview()}
};
$('discard').onclick=()=>{if(confirm('Discard this unconfirmed draft?')){draft=null;$('queueCount').textContent=0;showView('capture')}};
async function refreshHistory(){
  try{const h=await api('history');$('statRecords').textContent=h.summary.records;$('statSheets').textContent=h.summary.sheets;$('statCorrected').textContent=h.summary.corrected;$('historyCount').textContent=h.summary.records+' records';
    $('historyRows').innerHTML=h.records.length?h.records.map(r=>`<tr><td>${escapeHTML(r.sku)}</td><td>${r.quantity}</td><td>${escapeHTML(r.original_sku)} / ${escapeHTML(r.original_quantity)}</td><td>${pct(r.confidence)}</td><td><span class="status ${r.changed||r.flagged?'warn':''}">${r.changed?'Corrected':r.flagged?'Flag reviewed':'Verified'}</span></td><td>${escapeHTML(r.source)}</td><td>${escapeHTML(r.confirmed_at.replace('T',' ').slice(0,19))}</td></tr>`).join(''):'<tr><td colspan="7" class="table-empty">No confirmed inventory records yet. Start with a sample sheet.</td></tr>';
  }catch(e){$('historyRows').innerHTML='<tr><td colspan="7" class="table-empty">'+escapeHTML(e.message)+'</td></tr>'}
}
function renderLab(m){
  $('statAcc').textContent=pct(m.clean_test.accuracy);
  $('labMetrics').innerHTML=[['Accuracy',pct(m.clean_test.accuracy),'270 held-out real digits'],['Macro F1',pct(m.clean_test.macro_f1),'Equal weighting across classes'],['Stress-test accuracy',pct(m.stress_test.accuracy),m.stress_test.samples+' clean + transformed images'],['Review threshold',pct(m.threshold),'Minimum digit score for no flag']].map(x=>`<article><label>${x[0]}</label><strong>${x[1]}</strong><small>${x[2]}</small></article>`).join('');
  $('comparison').innerHTML=m.comparison.map(x=>`<div class="bar-row"><div class="bar-label"><span>${escapeHTML(x.model)}</span><b>${pct(x.validation_accuracy)}</b></div><div class="bar-track"><div class="bar ${x.model===m.model?'best':''}" style="width:${x.validation_accuracy*100}%"></div></div></div>`).join('');
  $('dataSplit').textContent='1,797 original samples split before augmentation: '+m.split.train+' train, '+m.split.validation+' validation, '+m.split.calibration+' calibration, '+m.split.test+' test. '+m.augmented_training_samples.toLocaleString()+' augmented training samples.';
  const cm=m.clean_test.confusion_matrix,max=Math.max(...cm.flat());let matrix='<span class="axis">↘</span>'+Array.from({length:10},(_,i)=>'<span class="axis">'+i+'</span>').join('');
  cm.forEach((row,i)=>{matrix+='<span class="axis">'+i+'</span>';row.forEach(v=>matrix+=`<span style="background:rgba(19,122,112,${.05+.85*v/max});color:${v/max>.48?'white':'#304b59'}" title="Actual ${i}, count ${v}">${v}</span>`)});$('matrix').innerHTML=matrix;
  const s=m.simulated_sheets;
  $('sheetMetrics').innerHTML=[['Rows evaluated',s.rows],['Exact 7-digit row accuracy',pct(s.exact_row_accuracy)],['Rows flagged',pct(s.review_rate)],['Unflagged rows',s.unflagged_rows],['Exact accuracy on unflagged rows',pct(s.unflagged_exact_accuracy)]].map(x=>`<div class="sheet-metric"><span>${x[0]}</span><b>${x[1]}</b></div>`).join('');
  $('limitations').innerHTML=m.limitations.map(x=>'<li>'+escapeHTML(x)+'</li>').join('');
}
async function init(){
  try{const h=await api('health');$('serverStatus').textContent='Inference ready';$('modelName').textContent=h.model+' · online';metrics=await api('metrics');renderLab(metrics);await refreshHistory()}
  catch(e){$('serverStatus').textContent='Connection failed';$('modelName').textContent='Offline';setMessage('captureMessage','Start the local Python server before using the dashboard.',true)}
}
init();
