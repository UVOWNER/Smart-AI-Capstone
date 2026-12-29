"""Small demonstration using manually selected regions of real handwritten notes.
The manually written questions and rubrics are for these notes. No teacher scores.
"""
from study_pipeline import ROOT, OUT, post, ocr, save
from pathlib import Path
import io, sys, json, time, hashlib, argparse
from PIL import Image, ImageOps
sys.path.insert(0,str(ROOT))
from rag.scanner import scan_document_bytes

cases=[
    (57,(58,99,384,152),'Give the surface area and volume of a sphere of radius r.', 'A = 4πr², V = 4πr³/3.', ['Surface area is 4πr².', 'Volume is (4/3)πr³.']),
    (57,(47,301,544,356),'State the derivative sign test for increasing and decreasing functions.', 'Positive derivative: increasing. Negative derivative: decreasing.', ['Positive derivative means increasing.', 'Negative derivative means decreasing.']),
    (57,(37,468,550,580),'Relate concavity to the signs of the second derivative.', 'Concave up: positive second derivative. Concave down: negative second derivative.', ['Concave up matches f double prime > 0.', 'Concave down matches f double prime < 0.']),
    (71,(110,53,719,158),'Give the transformations for reflection in the x-axis and y-axis.', 'Reflection in the x-axis: -f(x). Reflection in the y-axis: f(-x).', ['The reflected function in the x-axis is -f(x).','The reflected function in the y-axis is f(-x).']),
    (71,(90,718,726,780),'Describe the magnitude and direction of a zero vector.', 'It has zero magnitude. Its direction is undefined.', ['The magnitude is zero.','It has no defined direction.']),
]

def prepare():
    photos=sorted((ROOT/'datasets/scan_photos').glob('*.jpg'));pages={};samples=[]
    outdir=OUT/'notebook';outdir.mkdir(exist_ok=True)
    for i,(index,rect,q,ref,criteria) in enumerate(cases,1):
        src=photos[index]
        if index not in pages:
            data,meta=scan_document_bytes(src.read_bytes(),enhance=True)
            pages[index]=Image.open(io.BytesIO(data))
        page=pages[index];box=tuple(round(coord*dim/scale) for coord,dim,scale in zip(rect,page.size*2,(750,960)*2))
        region=page.crop(box);region.thumbnail((1500,600));sample=ImageOps.expand(region,border=38,fill='white');name=f'example-{i}.jpg'
        sample.save(outdir/name,quality=96)
        samples.append({'file':name,'page':src.name,'box':box,'input':{'question':q,'reference':ref,'lang':'en','criteria':[{'label':c,'points':5} for c in criteria]},'expected':10})
    (outdir/'examples.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf8')

def run():
    rows=[]
    for item in json.loads((OUT/'notebook/examples.json').read_bytes()):
        row={**item,'exact':False};start=time.monotonic()
        try:
            data=(OUT/'notebook'/item['file']).read_bytes()
            read=ocr(data,'en');row['ocr']=read
            r=post('mark',json={**item['input'],'text':read['text']}).json()
            row.update(result=r,exact=r['score']==item['expected'])
            print(item['file'],read['text'][:180],r['score'],flush=True)
        except Exception as e:row['error']=str(e)
        row['s']=round(time.monotonic()-start,3);rows.append(row)
    save('notes',rows,exact=sum(x['exact'] for x in rows))

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    else:run()
