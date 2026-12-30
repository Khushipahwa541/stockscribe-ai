"""Optional Playwright smoke tests. Requires playwright + chromium; starts server separately."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import os
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    for url,name in [('http://127.0.0.1:8765','server'),((ROOT/'StockScribe-AI-Demo.html').as_uri(),'offline')]:
        page.goto(url);page.wait_for_function("document.getElementById('serverStatus').textContent==='Inference ready'")
        if name=='server':page.screenshot(path=str(ROOT/'docs'/'dashboard.png'),full_page=True)
        page.get_by_role('button',name='Try sample sheet').click()
        page.locator('#reviewBody').wait_for(state='visible')
        assert page.locator('.review-card').count()==3
        data=page.evaluate("getCorrections()")
        if name=='server':
            reference=page.evaluate("draft.rows")
            page.screenshot(path=str(ROOT/'docs'/'review.png'),full_page=True)
        else:
            test=page.evaluate("draft.rows")
            for a,b in zip(reference,test):
                assert a['sku']==b['sku'] and a['quantity']==b['quantity'],str((a,b))
                assert max(abs(x['confidence']-y['confidence']) for x,y in zip(a['digits'],b['digits']))<.0002
        # Exercise corrected records.
        for i,row in enumerate(page.locator('.review-card').all()):
            row.locator('.sku').fill(str(1501+i))
            row.locator('.qty').fill(str(10+i))
        page.locator('#ack').check()
        page.locator('#confirm').click()
        page.locator('#history').wait_for(state='visible')
        page.wait_for_function("document.getElementById('historyRows').innerText.includes('1501')")
        page.get_by_role('button',name='Model evaluation').click()
        page.locator('#lab').wait_for(state='visible')
        assert page.locator('#matrix span').count()==121
        if name=='server':page.screenshot(path=str(ROOT/'docs'/'model-evaluation.png'),full_page=True)
        page.get_by_role('button',name='Scan & capture').click()
        page.get_by_role('button',name='Digital handwriting').click()
        assert page.locator('canvas').count()==21
        page.get_by_role('button',name='Recognize drawing').click()
        page.locator('#reviewBody').wait_for(state='visible')
        assert page.locator('.review-card .status.warn').count()==3
        page.on('dialog',lambda d:d.accept())
        page.locator('#discard').click()
        page.locator('#capture').wait_for(state='visible')
        print(name,'capture, review, correction, records, lab and blank drawing OK')
    assert not errors,errors
    browser.close()
