"""Image normalization, fixed-template generation, and digit inference."""
from __future__ import annotations
import base64, io, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import rotate, shift, gaussian_filter

WIDTH, HEIGHT = 960, 600
ROWS, COLS = 3, 7
X0, Y0, CELL_W, CELL_H, ROW_GAP = 178, 143, 92, 102, 23
RESAMPLE = Image.Resampling.LANCZOS
MAX_IMAGE_PIXELS = 16_000_000

def cell_box(row, col):
    x = X0 + col * CELL_W + (18 if col >= 4 else 0)
    y = Y0 + row * (CELL_H + ROW_GAP)
    return x, y, x + CELL_W, y + CELL_H

def digit_image(d):
    return Image.fromarray(np.uint8(np.clip(d / 16. * 255, 0, 255))).resize((64, 64), RESAMPLE)

def feature(image):
    """Automatic light/dark background, bounding-box normalization, 8×8 density."""
    gray = np.asarray(ImageOps.grayscale(image), dtype=np.float32)
    border = np.concatenate([gray[0], gray[-1], gray[:,0], gray[:,-1]])
    background = float(np.median(border))
    ink = (255 - gray) if background > 127 else gray
    ink = np.clip(ink - np.median(np.concatenate([ink[0], ink[-1], ink[:,0], ink[:,-1]])), 0, 255)
    peak = float(ink.max())
    if peak < 35:
        return None
    coords = np.argwhere(ink > max(25, peak * .20))
    if len(coords) < max(3, int(gray.size * .006)):
        return None
    y0,x0 = coords.min(axis=0)
    y1,x1 = coords.max(axis=0)+1
    if (y1-y0) < 3 or (x1-x0) < 2:
        return None
    crop = Image.fromarray((ink[y0:y1,x0:x1] / peak * 255).astype('uint8'))
    scale = 25 / max(crop.size)
    crop = crop.resize((max(1, round(crop.width*scale)),max(1,round(crop.height*scale))),RESAMPLE)
    frame=Image.new('L',(32,32))
    frame.paste(crop,((32-crop.width)//2,(32-crop.height)//2))
    density=np.asarray(frame.resize((8,8), Image.Resampling.BOX),dtype=np.float32)/255.
    return density.reshape(-1)

def distort(image, rng):
    arr=np.asarray(image,dtype=np.float32)/255
    arr=rotate(arr, rng.uniform(-14,14), reshape=False, order=1, mode='constant')
    arr=shift(arr,(rng.uniform(-4,4),rng.uniform(-4,4)),order=1,mode='constant')
    if rng.random()<.5: arr=gaussian_filter(arr,rng.uniform(.4,1.1))
    arr=np.clip(arr*rng.uniform(.75,1.15)+rng.normal(0,.018,arr.shape),0,1)
    return Image.fromarray(np.uint8(arr*255))

def decode_image(data):
    if not isinstance(data,str) or len(data)>13_000_000:
        raise ValueError("Image is missing or too large (limit: 9 MB).")
    try:
        raw=base64.b64decode(data.split(',',1)[-1],validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ('PNG','JPEG','WEBP'):
                raise ValueError('Use PNG, JPEG or WebP.')
            if image.width*image.height>MAX_IMAGE_PIXELS or min(image.size)<8:
                raise ValueError('Invalid image dimensions.')
            return ImageOps.exif_transpose(image).convert('RGB')
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Could not read image; use PNG, JPEG or WebP under 9 MB.") from exc

def sheet_cells(image):
    ratio=image.width/image.height
    if abs(ratio-WIDTH/HEIGHT)>.08:
        raise ValueError("Sheet aspect ratio does not match the template. Crop to its edges and straighten it.")
    image=image.resize((WIDTH,HEIGHT),RESAMPLE)
    cells=[]
    for r in range(ROWS):
        row=[]
        for c in range(COLS):
            x0,y0,x1,y1=cell_box(r,c)
            row.append(image.crop((x0+7,y0+7,x1-7,y1-7)))
        cells.append(row)
    return cells

def font(size,bold=False):
    try: return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size)
    except OSError: return ImageFont.load_default(size=size)

def create_sheet(images=None):
    img=Image.new('RGB',(WIDTH,HEIGHT),'white')
    d=ImageDraw.Draw(img)
    d.text((36,27),'STOCKSCRIBE / INVENTORY COUNT',font=font(25,True),fill='#182c3b')
    d.text((37,66),'Write one digit in each box. Use leading zeroes. Scan the entire aligned page.',font=font(15),fill='#45576a')
    d.line((36,103,924,103),fill='#adbbc6',width=2)
    d.text((X0,Y0-31),'SKU CODE  /  4 DIGITS',font=font(14,True),fill='#42566b')
    d.text((X0+4*CELL_W+18,Y0-31),'COUNT  /  3 DIGITS',font=font(14,True),fill='#42566b')
    for r in range(ROWS):
        d.text((38,Y0+r*(CELL_H+ROW_GAP)+31),f'ITEM {r+1:02d}',font=font(17,True),fill='#42566b')
        for c in range(COLS):
            x0,y0,x1,y1=cell_box(r,c)
            d.rectangle((x0,y0,x1-1,y1-1),outline='#9dabb5',width=2)
            if images is not None and images[r][c] is not None:
                icon=images[r][c].convert('L').resize((70,76),RESAMPLE)
                img.paste(ImageOps.invert(icon).convert('RGB'),(x0+11,y0+13))
    d.line((36,531,924,531),fill='#adbbc6',width=1)
    d.text((36,551),'StockScribe fixed-layout template v1.0  •  all rows must be reviewed before posting.',font=font(13),fill='#64748b')
    return img

def predict_cells(cells, bundle, threshold=None):
    threshold=float(bundle['threshold'] if threshold is None else threshold)
    rows=[]
    for r, row in enumerate(cells):
        if len(row)!=COLS: raise ValueError('Each row needs seven digit cells.')
        digits=[]
        for cell in row:
            f=feature(cell)
            if f is None:
                digits.append({'digit':None,'confidence':0.,'alternatives':[]})
                continue
            p=bundle['calibrator'].predict_proba(bundle['model'].decision_function([f]))[0]
            order=np.argsort(p)[::-1][:3]
            labels=bundle['calibrator'].classes_
            digits.append({'digit':int(labels[order[0]]),'confidence':round(float(p[order[0]]),4),
                'alternatives':[{'digit':int(labels[i]),'confidence':round(float(p[i]),4)} for i in order]})
        sku=''.join('?' if z['digit'] is None else str(z['digit']) for z in digits[:4])
        qty=''.join('?' if z['digit'] is None else str(z['digit']) for z in digits[4:])
        reasons=[]
        if '?' in sku+qty: reasons.append('Missing digit')
        if min(z['confidence'] for z in digits)<threshold: reasons.append('Low-confidence digit')
        if sku=='0000': reasons.append('Invalid zero SKU')
        rows.append({'row':r+1,'sku':sku,'quantity':qty,'confidence':round(min(z['confidence'] for z in digits),4),
                     'needs_review':bool(reasons),'reasons':reasons,'digits':digits})
    seen={}
    for row in rows:
        if '?' not in row['sku']:
            seen[row['sku']]=seen.get(row['sku'],0)+1
    for row in rows:
        if seen.get(row['sku'],0)>1:
            row['needs_review']=True
            row['reasons'].append('Duplicate SKU in sheet')
    return rows
