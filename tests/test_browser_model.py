"""Compare browser SVM/calibration implementation to Python across held-out digits."""
from pathlib import Path
import json, subprocess, tempfile
import joblib, numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from stocks.vision import digit_image, feature, sheet_cells
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    bundle=joblib.load(ROOT/'artifacts'/'model.joblib')
    ds=load_digits(); ids=np.arange(len(ds.target))
    _,rest=train_test_split(ids,test_size=.40,random_state=42,stratify=ds.target)
    _,rest=train_test_split(rest,train_size=.375,random_state=42,stratify=ds.target[rest])
    _,test=train_test_split(rest,train_size=.40,random_state=42,stratify=ds.target[rest])
    X=np.asarray([feature(digit_image(ds.images[i])) for i in test])
    expected=bundle['calibrator'].predict_proba(bundle['model'].decision_function(X))
    # Extract identical generated weights, not an independent JS training approximation.
    html=(ROOT/'StockScribe-AI-Demo.html').read_text()
    model=html.split('const MODEL=',1)[1].split(';\n/* Self-contained',1)[0]
    js=(ROOT/'web'/'offline.js').read_text().split('function med',1)[0]
    script=js+'\nconst MODEL='+model+';\nconst X='+json.dumps(X.tolist())+';\nconsole.log(JSON.stringify(X.map(x=>svmProb(x,MODEL))));'
    with tempfile.TemporaryDirectory() as directory:
        file=Path(directory)/'test.js'; file.write_text(script)
        out=subprocess.run(['node',str(file)],check=True,capture_output=True,text=True)
    got=np.asarray(json.loads(out.stdout))
    err=float(np.max(np.abs(expected-got)))
    assert np.array_equal(expected.argmax(1),got.argmax(1)), 'Prediction mismatch'
    assert err<1e-5,err
    print(f'Browser SVM parity: {len(X)}/{len(X)} labels match; max probability deviation {err:.2e}')
