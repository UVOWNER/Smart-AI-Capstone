"""Exercise the same localhost routes as the workbench. No teacher labels or cloud requests."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import re, argparse, hashlib, io, time, json, statistics, math, datetime, sys, os
import requests
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'eval/exhibition'
URL='http://127.0.0.1:3011/api/'
def post(route,**kwargs):
    r=requests.post(URL+route,timeout=210,**kwargs)
    if not r.ok:raise RuntimeError(f'{route}: {r.status_code}, {r.text[:150]}')
    return r

def ocr(content,lang):
    return post('ocr',files={'images':('test.jpg',content,'image/jpeg')},data={'lang':lang}).json()

def save(name,rs,**extra):
    times=sorted(r['s'] for r in rs)
    data={'run_at':datetime.datetime.now().isoformat(), 'n':len(rs),'failed':sum('error' in r for r in rs),'median_seconds':round(statistics.median(times),3),'p95_seconds':times[math.ceil(len(rs)*.95)-1],**extra}
    print(name,data,flush=True)
    data['rows']=rs
    f=OUT/(name+'.json')
    if f.exists():f.rename(OUT/(name+datetime.datetime.now().strftime('-%Y%m%d-%H%M%S')+'.json'))
    f.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def printed():
    rows=[]
    bank=sorted(json.loads((OUT/'controlled.json').read_bytes()),key=lambda v:v['id'])
    # One complete, one unit error, one wrong, one arithmetic error from three topics.
    cases=[x for x in bank if x['id'][:2] in ('01','02','03') and x['id'][3:] in ('01','03','07','08')]
    folder=OUT/'practice';folder.mkdir(exist_ok=True)
    for n,item in enumerate(cases):
        for c,k in zip(item['input']['criteria'],('model','model','number','unit')):c['check']=k
        work=item['input'].copy();work.update(lang='en',question=next(x['input']['question'] for x in bank if x['id'][:2]==item['id'][:2] and x['id'][3:]=='01'))
        nums=re.findall(r'\d+',work['reference']);a,b=nums[:2]
        for v in (a,b):work['question']=re.sub(r'\d+',lambda m:'@' if m.start()==re.search(r'\d+',work['question']).start() else m[0],work['question'],count=1)
        work['question']=work['question'].replace('@',a,1).replace('@',b,1)
        img=Image.new('RGB',(1080,680),(73,83,99));d=ImageDraw.Draw(img)
        d.rectangle((65,47,1010,640),fill=(249,247,239));font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',68)
        text=work['text'].replace('; ','\n');d.multiline_text((146,194),text,font=font,spacing=30,fill=(15,39,83));f=folder/(item['id']+'.jpg');img.save(f,quality=94)
        row={'id':item['id'],'kind':item['kind'],'input':dict(work),'expected':sum(item['expected']),'exact':False};start=time.monotonic()
        try:
            scan=post('scan',files={'image':(f.name,f.read_bytes(),'image/jpeg')},data={'enhance':'1','mode':'color'})
            meta=json.loads(scan.headers['x-scan-meta']);row['scan']=meta
            if not meta['quality']['ok'] or meta.get('recovered'):raise ValueError('Quality gate paused')
            read=ocr(scan.content,'en');row['ocr']=read
            work['text']=read['text'];r=post('mark',json=work).json()
            row.update(result=r,exact=r['score']==row['expected'])
        except Exception as e:row['error']=str(e)
        row['s']=round(time.monotonic()-start,3);rows.append(row)
    save('paper',rows,exact=sum(x['exact'] for x in rows))

def linecheck(lang,count):
    from rapidfuzz.distance import Levenshtein
    def norm(t):
        if lang=='ar':
            t=re.sub(r'[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]','',t)
            t=re.sub(r'[إأآٱ]','ا',t).replace('ى','ي').replace('ة','ه')
        else:t=t.lower()
        return ' '.join(re.sub(r'[^\w\s]',' ',t).split())
    src=ROOT/'datasets'/('ocr_'+lang);rows=[]
    for item in json.loads((src/'manifest_n60_s42.json').read_bytes())[:count]:
        p=src/Path(item['image_path']).name
        ref=norm(item['gt']);assert ref
        row={'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'ref':ref,'prediction':''};t=time.monotonic()
        try:
            r=ocr(p.read_bytes(),lang);row.update(prediction=r['text'],engine=r['engine'])
        except Exception as e:row.update(error=str(e))
        row['s']=round(time.monotonic()-t,3); row['edits']=Levenshtein.distance(ref,norm(row['prediction']));rows.append(row)
        if len(rows)>=3 and all('error' in x for x in rows[-3:]):raise RuntimeError(row['error'])
    chars=sum(len(r['ref']) for r in rows);edits=sum(r['edits'] for r in rows)
    save('lines_'+lang,rows,characters=chars,edits=edits,accuracy=round(100*(1-edits/chars),2))

def textbook():
    tests=[('State Newton’s second law of motion and write its vector equation.', 'اذكر قانون نيوتن الثاني للحركة واكتب معادلته المتجهة.'),('What is the kinetic energy of a 2 kg object moving at 3 m/s?','ما طاقة حركة جسم كتلته ٢ كجم يتحرك بسرعة ٣ م/ث؟'),('Who won the 2022 FIFA World Cup?', 'من فاز بكأس العالم لكرة القدم عام ٢٠٢٢؟')]
    rows=[]
    for pair in tests:
        for question,lang in zip(pair,('en','ar')):
            row={'question':question,'lang':lang};t=time.monotonic()
            try:
                d=post('ask',json=row).json();row['response']=d
                print(lang,d['abstained'],d['answer'][:270],flush=True)
            except Exception as e:row['error']=str(e)
            row['s']=round(time.monotonic()-t,3);rows.append(row)
    save('textbook',rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tasks',nargs='+');ap.add_argument('--count',type=int,default=60);args=ap.parse_args()
    assert requests.get(URL+'engine',timeout=10).json()['profile']=='edge_only'
    for k in args.tasks:
        if k=='paper':printed()
        elif k=='ask':textbook()
        elif k in ('en','ar'):linecheck(k,args.count)
        else:raise ValueError('Expected paper, ask, en or ar')
