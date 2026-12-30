"""FastAPI service with validated inference and transactional human review."""
from __future__ import annotations
import csv, io, json, os, re, sqlite3, uuid
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .vision import decode_image, sheet_cells, predict_cells

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts'
DB=Path(os.getenv('STOCKSCRIBE_DB',str(ROOT/'runtime'/'inventory.sqlite3')))
app=FastAPI(title='StockScribe AI',version='1.0.0',description='Human-reviewed handwriting recognition for fixed inventory count sheets.')
bundle=joblib.load(ART/'model.joblib')
metrics=json.loads((ART/'metrics.json').read_text())
@contextmanager
def db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    conn=sqlite3.connect(DB,timeout=15)
    conn.row_factory=sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS drafts(
        id TEXT PRIMARY KEY, created TEXT NOT NULL, source TEXT NOT NULL,
        prediction TEXT NOT NULL, confirmed TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS inventory(
        draft_id TEXT NOT NULL, row_num INTEGER NOT NULL, sku TEXT NOT NULL,
        quantity INTEGER NOT NULL, original_sku TEXT NOT NULL, original_quantity TEXT NOT NULL,
        confidence REAL NOT NULL, flagged INTEGER NOT NULL, changed INTEGER NOT NULL,
        confirmed_at TEXT NOT NULL, PRIMARY KEY(draft_id,row_num))""")
    try:
        with conn:
            yield conn
    finally:
        conn.close()
def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def draft(rows,source):
    key=uuid.uuid4().hex
    with db() as con: con.execute('INSERT INTO drafts VALUES (?,?,?,?,NULL)',(key,now(),source,json.dumps(rows)))
    return {'draft_id':key,'source':source,'rows':rows,'threshold':bundle['threshold']}
class Scan(BaseModel): image:str=Field(max_length=13_000_000)
class Draw(BaseModel): rows:list[list[str]]=Field(min_length=3,max_length=3)
class Correction(BaseModel):
    row:int=Field(ge=1,le=3)
    sku:str=Field(min_length=4,max_length=4,pattern=r'^[0-9]{4}$')
    quantity:str=Field(min_length=1,max_length=3,pattern=r'^[0-9]{1,3}$')
class Confirmation(BaseModel):
    draft_id:str=Field(pattern=r'^[0-9a-f]{32}$')
    rows:list[Correction]=Field(min_length=3,max_length=3)
    acknowledged:bool
@app.get('/api/health')
def health(): return {'status':'ok','model':bundle['model_name'],'version':bundle['version']}
@app.get('/api/metrics')
def get_metrics(): return metrics
@app.get('/api/template')
def template(): return FileResponse(ART/'blank-template.png',media_type='image/png',filename='stockscribe-template.png')
@app.get('/api/sample-image')
def sample_image(): return FileResponse(ART/'sample-sheet.png',media_type='image/png')
@app.post('/api/sample')
def sample():
    from PIL import Image
    rows=predict_cells(sheet_cells(Image.open(ART/'sample-sheet.png')),bundle)
    return draft(rows,'sample')
@app.post('/api/scan')
def scan(payload:Scan):
    try: rows=predict_cells(sheet_cells(decode_image(payload.image)),bundle)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    return draft(rows,'uploaded scan')
@app.post('/api/draw')
def draw(payload:Draw):
    try:
        if any(len(r)!=7 for r in payload.rows): raise ValueError('Every row requires seven cells.')
        rows=predict_cells([[decode_image(x) for x in row] for row in payload.rows],bundle)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    return draft(rows,'digital ink')
@app.post('/api/confirm')
def confirm(payload:Confirmation):
    if not payload.acknowledged: raise HTTPException(400,'Explicit confirmation is required.')
    if {r.row for r in payload.rows}!={1,2,3}: raise HTTPException(422,'Rows 1–3 must be submitted exactly once.')
    if any(r.sku=='0000' for r in payload.rows): raise HTTPException(422,'SKU 0000 is invalid.')
    if len({r.sku for r in payload.rows})!=3: raise HTTPException(422,'SKUs must be unique within a sheet.')
    with db() as con:
        con.execute('BEGIN IMMEDIATE')
        record=con.execute('SELECT * FROM drafts WHERE id=?',(payload.draft_id,)).fetchone()
        if not record: raise HTTPException(404,'Draft not found.')
        if record['confirmed']: raise HTTPException(409,'This draft has already been confirmed.')
        predictions={r['row']:r for r in json.loads(record['prediction'])}
        timestamp=now()
        for r in payload.rows:
            p=predictions[r.row]
            corrected=r.quantity.zfill(3)
            changed=int(r.sku!=p['sku'] or corrected!=p['quantity'])
            con.execute('INSERT INTO inventory VALUES (?,?,?,?,?,?,?,?,?,?)',
                (payload.draft_id,r.row,r.sku,int(r.quantity),p['sku'],p['quantity'],p['confidence'],int(p['needs_review']),changed,timestamp))
        con.execute('UPDATE drafts SET confirmed=? WHERE id=?',(timestamp,payload.draft_id))
    return {'status':'confirmed','records':3,'confirmed_at':timestamp}
@app.get('/api/history')
def history():
    with db() as con:
        rows=[dict(r) for r in con.execute('SELECT i.*, d.source FROM inventory i JOIN drafts d ON i.draft_id=d.id ORDER BY confirmed_at DESC,row_num LIMIT 300')]
        summary=dict(con.execute('SELECT COUNT(*) AS records,COUNT(DISTINCT draft_id) AS sheets,COALESCE(SUM(changed),0) AS corrected,COALESCE(SUM(flagged),0) AS flagged FROM inventory').fetchone())
    return {'records':rows,'summary':summary}
@app.get('/api/export')
def export():
    with db() as con:
        cur=con.execute('''SELECT i.*,d.source FROM inventory i JOIN drafts d ON i.draft_id=d.id ORDER BY confirmed_at DESC,row_num''')
        headers=[d[0] for d in cur.description]; values=cur.fetchall()
    out=io.StringIO(); writer=csv.writer(out); writer.writerow(headers); writer.writerows(values)
    return StreamingResponse(iter([out.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=stockscribe-inventory.csv'})
app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')
