"""Train reproducibly; raw digit splits occur before augmentation."""
from pathlib import Path
import json, time
import joblib, numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss
from stocks.vision import digit_image, distort, feature, create_sheet, sheet_cells, predict_cells

ROOT=Path(__file__).parent
OUT=ROOT/'artifacts'
OUT.mkdir(exist_ok=True)
SEED=42
rng=np.random.default_rng(SEED)
ds=load_digits()
idx=np.arange(len(ds.target))
train_idx, rest = train_test_split(idx, test_size=.40, random_state=SEED,stratify=ds.target)
val_idx, rest = train_test_split(rest, train_size=.375,random_state=SEED,stratify=ds.target[rest])
cal_idx, test_idx = train_test_split(rest, train_size=.40,random_state=SEED,stratify=ds.target[rest])
assert len(set(train_idx)&set(test_idx))==0
def dataset(ids, copies=0):
    X,y=[],[]
    for i in ids:
        im=digit_image(ds.images[i])
        for j in range(copies+1):
            X.append(feature(im if j==0 else distort(im,rng)))
            y.append(ds.target[i])
    return np.asarray(X),np.asarray(y)
Xtr,ytr=dataset(train_idx,5)
Xv,yv=dataset(val_idx,1)
Xcal,ycal=dataset(cal_idx,2)
Xt,yt=dataset(test_idx)
Xd,yd=dataset(test_idx,2)
models={'Majority baseline':DummyClassifier(strategy='most_frequent'),
        'Logistic regression':LogisticRegression(max_iter=500,C=4),
        'RBF SVM':SVC(C=14,gamma='scale',decision_function_shape='ovr')}
comparison=[]
for name, model in models.items():
    t=time.perf_counter()
    model.fit(Xtr,ytr)
    pred=model.predict(Xv)
    comparison.append({'model':name,'validation_accuracy':round(accuracy_score(yv,pred),4),
        'validation_macro_f1':round(f1_score(yv,pred,average='macro'),4),
        'fit_seconds':round(time.perf_counter()-t,3)})
    print(comparison[-1],flush=True)
# Choose highest validation accuracy among trainable candidates. Calibration is independent.
best_name=max(comparison,key=lambda x:x['validation_accuracy'])['model']
model=models[best_name]
cal=LogisticRegression(max_iter=1000,C=1.5).fit(model.decision_function(Xcal),ycal)
pcal=cal.predict_proba(model.decision_function(Xcal))
candidates=[]
for t in [.70,.75,.80,.85,.90,.92,.95,.97]:
    mask=pcal.max(axis=1)>=t
    coverage=mask.mean()
    accuracy=(cal.classes_[pcal.argmax(axis=1)][mask]==ycal[mask]).mean() if mask.any() else 0.
    candidates.append({'threshold':t,'coverage':round(float(coverage),4),'accuracy':round(float(accuracy),4)})
eligible=[x for x in candidates if x['accuracy']>=.98 and x['coverage']>=.40]
threshold=max(eligible,key=lambda x:x['coverage'])['threshold'] if eligible else .90
bundle={'model':model,'calibrator':cal,'threshold':threshold,'model_name':best_name,'version':'1.0.0'}
joblib.dump(bundle,OUT/'model.joblib',compress=3)
def score(X,y):
    p=cal.predict_proba(model.decision_function(X))
    pred=cal.classes_[p.argmax(axis=1)]; mask=p.max(axis=1)>=threshold
    return {'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro')),
            'log_loss':float(log_loss(y,p,labels=cal.classes_)),
            'coverage':float(mask.mean()),'accepted_accuracy':float((pred[mask]==y[mask]).mean()) if mask.any() else None,
            'confusion_matrix':confusion_matrix(y,pred,labels=np.arange(10)).tolist(),
            'samples':len(y)}
clean=score(Xt,yt); augmented=score(Xd,yd)
# Simulate aligned warehouse sheets from held-out real digit crops only.
pool={d:test_idx[ds.target[test_idx]==d] for d in range(10)}
rng2=np.random.default_rng(123)
sample_truth=[]
sample_selected=False
all_rows=exact=flagged=accepted=accepted_exact=0
for sheet_i in range(60):
    truth=[]; imgs=[]
    for row in range(3):
        sku=f'{rng2.integers(1,10000):04d}'
        qty=f'{rng2.integers(0,1000):03d}'
        truth.append((sku,qty))
        imgs.append([distort(digit_image(ds.images[rng2.choice(pool[int(c)])]),rng2) for c in sku+qty])
    sheet=create_sheet(imgs)
    results=predict_cells(sheet_cells(sheet),bundle)
    for got,(sku,qty) in zip(results,truth):
        correct=got['sku']==sku and got['quantity']==qty
        all_rows+=1; exact+=correct; flagged+=got['needs_review']
        if not got['needs_review']: accepted+=1; accepted_exact+=correct
    challenging=any(got["needs_review"] and (got["sku"]!=sku or got["quantity"]!=qty) for got,(sku,qty) in zip(results,truth))
    if sheet_i==0 or (challenging and not sample_selected):
        sample_selected=challenging
        sheet.save(OUT/'sample-sheet.png')
        sample_truth=[{'sku':sku,'quantity':qty} for sku,qty in truth]
create_sheet().save(OUT/'blank-template.png')
(OUT/'sample-truth.json').write_text(json.dumps(sample_truth,indent=2))
metrics={'model':best_name,'version':'1.0.0','dataset':'UCI optical recognition of handwritten digits (scikit-learn load_digits)',
 'source':'https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
 'seed':SEED,'split':{'train':len(train_idx),'validation':len(val_idx),'calibration':len(cal_idx),'test':len(test_idx)},
 'augmented_training_samples':len(ytr),'comparison':comparison,'threshold':threshold,'threshold_selection':candidates,
 'clean_test':clean,'stress_test':augmented,
 'simulated_sheets':{'sheets':60,'rows':all_rows,'exact_row_accuracy':exact/all_rows,'review_rate':flagged/all_rows,
    'unflagged_rows':accepted,'unflagged_exact_accuracy':accepted_exact/accepted if accepted else None},
 'limitations':['Real data are isolated low-resolution handwritten digits, not actual warehouse scans.',
    'Stress images and sheets are simulated from the held-out samples. Repeated digit samples are not independent.',
    'Threshold is a review heuristic, not a guarantee. All rows require explicit human confirmation.',
    'Only the fixed, aligned template and Arabic numerals 0–9 are supported.']}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps({k:metrics[k] for k in ('model','split','threshold','simulated_sheets')},indent=2))
print('Clean',clean['accuracy'],'stress',augmented['accuracy'],flush=True)
