"""Controlled numerical marking: create a fixed bank, then send only inputs to the real gateway."""
from pathlib import Path
import argparse, json, time, statistics, math, random, hashlib, datetime, csv
from collections import Counter
import requests

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'eval/exhibition'
BANK=OUT/'controlled.json'
URL='http://127.0.0.1:3011'
def examples():
    # Explicit elementary relationships. Expected points are set by the constructed evidence, never by the model.
    topics=[
        ('A cart of mass {a} kg accelerates at {b} m/s². Find the net force.', 'عربة كتلتها {a} كجم تتحرك بعجلة {b} م/ث². احسب محصلة القوة.', 'F = ma','N','J'),
        ('A resistor of {a} Ω carries {b} A. Find the voltage across it.', 'مقاومة قيمتها {a} أوم يمر بها تيار {b} أمبير. احسب فرق الجهد.', 'V = RI','V','A'),
        ('A constant force of {a} N moves a box {b} m in the force direction. Find the work done.', 'قوة ثابتة مقدارها {a} نيوتن تحرك صندوقًا مسافة {b} متر في اتجاهها. احسب الشغل.', 'W = Fd','J','N'),
        ('A car moves at {a} m/s for {b} s. Find the distance travelled.', 'تتحرك سيارة بسرعة ثابتة {a} م/ث لمدة {b} ثوانٍ. احسب المسافة.', 'd = vt','m','s'),
        ('A device draws {b} A at {a} V. Calculate its electrical power.', 'جهاز يعمل عند جهد {a} فولت ويمر به تيار {b} أمبير. احسب قدرته.', 'P = VI','W','V'),
        ('A sample contains {a} mol of a substance with molar mass {b} g/mol. Calculate its mass.', 'عينة مقدارها {a} مول من مادة كتلتها المولية {b} جم/مول. احسب كتلتها.', 'm = nM','g','mol'),
        ('A conductor carries {a} A for {b} seconds. Calculate the charge transferred.', 'يمر تيار شدته {a} أمبير لمدة {b} ثوانٍ. احسب الشحنة المنقولة.', 'Q = It','C','A'),
        ('A body of mass {a} kg moves at {b} m/s. Find its momentum magnitude.', 'جسم كتلته {a} كجم يتحرك بسرعة {b} م/ث. احسب مقدار كمية التحرك.', 'p = mv','kg·m/s','J'),
        ('A heater produces {a} W for {b} seconds. Find the energy released.', 'سخان قدرته {a} وات يعمل لمدة {b} ثوانٍ. احسب الطاقة المنطلقة.', 'E = Pt','J','W'),
        ('A wave has frequency {a} Hz and wavelength {b} m. Find its speed.', 'موجة ترددها {a} هرتز وطولها الموجي {b} متر. احسب سرعتها.', 'v = fλ','m/s','Hz')]
    all_cases=[]
    for i,(en,ar,law,u,wrong) in enumerate(topics):
        for j in range(10):
            a=3+(i*3+j*2)%17; b=2+(j+i*2)%8; value=a*b
            sub=f'{a} × {b}'; answer=f'{value} {u}'; symbol=law.split()[0]
            kind,response,marks=[
                ('complete',f'{law}\n{sub} = {answer}',[3,2,3,2]),
                ('complete',f'{law}; {symbol} = {b} * {a} = {answer}',[3,2,3,2]),
                ('incorrect',f'{a} + {b} = {a+b} {wrong}',[0,0,0,0]),
                ('incorrect',f'{value+4} {wrong}',[0,0,0,0]),
                ('partial',answer,[0,0,3,2]),
                ('partial',f'{law}\n{symbol} = {value}',[3,0,3,0]),
                ('wrong unit',f'{law}\n{sub} = {value} {wrong}',[3,2,3,0]),
                ('arithmetic',f'{law}\n{sub} = {value+2} {u}',[3,2,0,2]),
                ('unfinished',f'{law}\n{symbol} = {sub}',[3,2,0,0]),
                ('Arabic wording',f'{law}\n{sub}\nالإجابة النهائية: {answer}',[3,2,3,2]),
            ][j]
            arabic=(i+j)%2==1 if j not in (0,9) else j==9
            labels=[f'State the symbolic relation {law} or an equivalent expression.',f'Show the numerical substitution {sub} or equivalent, independently of arithmetic.',f'Final numerical result is {value}, ignoring units.',f'Final unit is {u}, independently of the value.']
            data={'question':(ar if arabic else en).format(a=a,b=b),'lang':'ar' if arabic else 'en','reference':f'{law}; {sub} = {answer}','text':response,'criteria':[{'label':l,'points':p} for l,p in zip(labels,[3,2,3,2])]}
            all_cases.append({'id':f'{i+1:02d}-{j+1:02d}','kind':kind,'input':data,'expected':marks})
    random.Random(19310).shuffle(all_cases)
    return all_cases

def run(limit):
    rows=json.loads(BANK.read_bytes())[:limit];stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S'); dest=OUT/('marking-'+stamp);dest.mkdir()
    assert requests.get(URL+'/api/engine',timeout=10).json()['profile']=='edge_only'
    records=[]
    with (dest/'rows.jsonl').open('x',encoding='utf8') as log:
        for n,item in enumerate(rows,1):
            t=time.monotonic();r={**item,'exact':False,'prediction':None}
            try:
                response=requests.post(URL+'/api/mark',json=item['input'],timeout=150)
                response.raise_for_status();d=response.json()
                assert not d['from_cache'] and d['route']['provider']=='local'
                r.update(prediction=d['score'],exact=d['score']==sum(item['expected']),result=d)
            except Exception as err:r['error']=str(err)
            r['seconds']=round(time.monotonic()-t,3);records.append(r);log.write(json.dumps(r,ensure_ascii=False)+'\n');log.flush()
            if n%10==0:print(n,'completed',flush=True)
            if n>=3 and all(x.get('error') for x in records[-3:]):raise RuntimeError(records[-1]['error'])
    def summary(rs):return {'n':len(rs),'exact':sum(r['exact'] for r in rs),'failed':sum('error' in r for r in rs)}
    secs=sorted(x['seconds'] for x in records)
    out={**summary(records),'run':dest.name,'sha256':hashlib.sha256(BANK.read_bytes()).hexdigest(),'median_seconds':round(statistics.median(secs),2),'p95_seconds':secs[math.ceil(len(secs)*.95)-1],
         'groups':{k:summary([r for r in records if r['kind']==k]) for k in sorted(set(r['kind'] for r in records))},
         'languages':{l:summary([r for r in records if r['input']['lang']==l]) for l in ['en','ar']}}
    (dest/'summary.json').write_text(json.dumps(out,indent=2));print(out)
    if len(rows)==100:(OUT/'marking.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--limit',type=int,default=100);args=ap.parse_args()
    if args.prepare:
        with BANK.open('x',encoding='utf8') as f:json.dump(examples(),f,ensure_ascii=False,indent=2)
        print('Fixed bank:',len(examples()),hashlib.sha256(BANK.read_bytes()).hexdigest())
    else:run(args.limit)
