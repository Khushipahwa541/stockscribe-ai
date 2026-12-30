import base64, io, json, os, tempfile, unittest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
from stocks.vision import feature, create_sheet, sheet_cells, predict_cells
import numpy as np

tmp=tempfile.TemporaryDirectory()
os.environ['STOCKSCRIBE_DB']=str(Path(tmp.name)/'test.sqlite3')
from stocks.app import app, bundle, metrics, ART
client=TestClient(app)
def encode(im):
    data=io.BytesIO();im.save(data,format='PNG')
    return base64.b64encode(data.getvalue()).decode()
class VisionTests(unittest.TestCase):
    def test_blank(self):
        self.assertIsNone(feature(Image.new('RGB',(100,100),'white')))
        self.assertIsNone(feature(Image.new('RGB',(100,100),'black')))
    def test_template(self):
        cells=sheet_cells(create_sheet())
        self.assertEqual([len(r) for r in cells],[7,7,7])
        rows=predict_cells(cells,bundle)
        self.assertTrue(all(r['needs_review'] and '?' in r['sku'] for r in rows))
    def test_aspect_rejected(self):
        with self.assertRaises(ValueError):
            sheet_cells(Image.new('RGB',(100,100)))
    def test_model_metrics(self):
        self.assertEqual(sum(metrics['split'].values()),1797)
        self.assertEqual(metrics['clean_test']['samples'],metrics['split']['test'])
        self.assertGreater(metrics['clean_test']['accuracy'],.9)
        self.assertLessEqual(metrics['simulated_sheets']['exact_row_accuracy'],1)
class ApiTests(unittest.TestCase):
    def test_health_and_metrics(self):
        self.assertEqual(client.get('/api/health').status_code,200)
        self.assertEqual(client.get('/api/metrics').json()['model'],'RBF SVM')
    def test_bad_upload(self):
        self.assertEqual(client.post('/api/scan',json={'image':'bad'}).status_code,422)
        self.assertEqual(client.post('/api/scan',json={'image':encode(Image.new('RGB',(100,100)))}).status_code,422)
    def test_submit_blank_drawing(self):
        blank=encode(Image.new('RGB',(80,80),'white'))
        res=client.post('/api/draw',json={'rows':[[blank]*7]*3})
        self.assertEqual(res.status_code,200,res.text)
        self.assertTrue(all(row['needs_review'] for row in res.json()['rows']))
    def test_upload_equivalent_to_sample(self):
        with Image.open(ART/'sample-sheet.png') as im:
            s=client.post('/api/scan',json={'image':encode(im)})
        p=client.post('/api/sample')
        self.assertEqual(s.status_code,200,s.text)
        self.assertEqual(s.json()['rows'],p.json()['rows'])
    def test_confirm_and_audit(self):
        p=client.post('/api/sample').json()
        rows=[{'row':i+1,'sku':f'{1000+i:04}','quantity':str(i+1)} for i in range(3)]
        body={'draft_id':p['draft_id'],'rows':rows,'acknowledged':False}
        self.assertEqual(client.post('/api/confirm',json=body).status_code,400)
        body['acknowledged']=True
        wrong=[dict(r,sku='1234') for r in rows]
        self.assertEqual(client.post('/api/confirm',json=dict(body,rows=wrong)).status_code,422)
        self.assertEqual(client.post('/api/confirm',json=body).status_code,200)
        self.assertEqual(client.post('/api/confirm',json=body).status_code,409)
        history=client.get('/api/history').json()
        found=[r for r in history['records'] if r['draft_id']==p['draft_id']]
        self.assertEqual(len(found),3)
        self.assertEqual(found[0]['original_sku'],p['rows'][0]['sku'])
        self.assertIn('original_sku',client.get('/api/export').text)
if __name__=='__main__':unittest.main()
