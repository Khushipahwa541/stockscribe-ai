"""Export the fitted SVM + calibration weights as a self-contained browser demo."""
from pathlib import Path
import base64,json
import joblib
from PIL import Image
from stocks.vision import feature,sheet_cells
ROOT=Path(__file__).parent
A=ROOT/'artifacts'
b=joblib.load(A/'model.joblib'); m=b['model']; cal=b['calibrator']
def aslist(a):return a.round(9).tolist()
def b64(p):return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()
sample_features=[[feature(im).tolist() for im in row] for row in sheet_cells(Image.open(A/'sample-sheet.png'))]
model={'sv':aslist(m.support_vectors_),'dual':aslist(m.dual_coef_),'intercept':aslist(m.intercept_),
       'nSupport':m.n_support_.tolist(),'gamma':m._gamma,'calCoef':aslist(cal.coef_),
       'calIntercept':aslist(cal.intercept_),'threshold':b['threshold'],'sampleFeatures':sample_features,
       'metrics':json.loads((A/'metrics.json').read_text()),'sample':b64(A/'sample-sheet.png'),'template':b64(A/'blank-template.png')}
html=(ROOT/'web'/'index.html').read_text()
html=html.replace('<link rel="stylesheet" href="/style.css">','<style>\n'+(ROOT/'web'/'style.css').read_text()+'\n</style>')
html=html.replace('<script src="/app.js"></script>','<script>\nconst MODEL='+json.dumps(model,separators=(',',':'))+';\n'+(ROOT/'web'/'offline.js').read_text()+'\n</script>\n<script>\n'+(ROOT/'web'/'app.js').read_text()+'\n</script>')
html=html.replace('Capture counts, verify model predictions, and export clean records.','Offline demo · runs the exported SVM locally in your browser. Uploaded images use browser-based preprocessing.')
(ROOT/'StockScribe-AI-Demo.html').write_text(html)
print('Demo size:', (ROOT/'StockScribe-AI-Demo.html').stat().st_size)
