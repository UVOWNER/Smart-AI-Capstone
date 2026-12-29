"""Independent short explanation exercise. Prepare once, then score without special quantity checks."""
from pathlib import Path
import json,hashlib,sys,random,datetime,time,requests,statistics,math
E=Path(__file__).resolve().parent/'exhibition'
BANK=E/'concepts.json'
def cases():
    topics=[
        ('en','A puck slides east at 4 m/s with zero net force. Describe its acceleration, speed and direction.',
        ['Acceleration is zero.','Speed stays constant at its initial value.','Motion continues to the east.'],
        [('It keeps going east at the same four metres per second. Its velocity does not change, so acceleration is zero.', '111'),('It continues east, but slows down because the push is gone.', '001'),('It immediately stops and then accelerates to the west.', '000')]),
        ('ar','ما الفرق بين الكتلة والوزن عند نقل جسم من الأرض إلى القمر؟ وضّح السبب.',
        ['كتلة الجسم تبقى ثابتة.','وزن الجسم يقل.','السبب أن عجلة الجاذبية على القمر أقل منها على الأرض.'],
        [('نفس كمية المادة ستبقى، أي أن الكتلة لن تتغير. وزنه هيقل لأن جاذبية القمر أضعف من الأرض.', '111'),('الكتلة ثابتة والوزن كمان ثابت لأنهما حاجة واحدة.', '100'),('الكتلة تزيد والوزن يزيد لأن جذب القمر أقوى.', '000')]),
        ('en','Explain how a catalyst changes activation energy, reaction rate and the equilibrium constant at fixed temperature.',
        ['Activation energy decreases.','The reaction proceeds faster.','The equilibrium constant stays unchanged.'],
        [('It gives a lower barrier path so the reaction speeds up. K stays the same.', '111'),('The rate goes up and the energy barrier comes down, so the equilibrium constant rises too.', '110'),('The catalyst raises the barrier and slows the reaction down. K falls.', '000')]),
        ('ar','قارن توصيل مصباحين متماثلين على التوازي بمصدر مثالي: ما فرق الجهد على كل فرع؟ وكيف يتوزع التيار؟ وماذا يحدث للآخر إذا انقطع أحد المصباحين؟',
        ['فرق الجهد على كل مصباح يساوي جهد المصدر.','التيار يتوزع بالتساوي بين الفرعين.','يظل المصباح الآخر مضيئًا عند انقطاع أحدهما.'],
        [('كل واحد يأخذ جهد البطارية كله، والتيار بالنصف بينهما. لو واحد اتحرق التاني يفضل منوّر.', '111'),('لكل مصباح نفس جهد المصدر، لكن التيار كله يمر في الأول، وإذا تعطل انطفأ الاثنان.', '100'),('كل واحد ياخد نصف الجهد والتيار يمر كله في فرع واحد ولو انقطع تنطفئ الدائرة كلها.', '000')]),
        ('en','A wave enters a medium where its speed is lower. What happens to its frequency and wavelength? Give the wave equation.',
        ['Frequency stays constant.','Wavelength decreases.','States speed = frequency times wavelength or a rearrangement.'],
        [('The source sets the frequency, which is unchanged. Since wavelength equals speed divided by frequency, crests are closer together.', '111'),('The wavelength shrinks. The frequency must decrease as well.', '010'),('The frequency doubles and the wavelength increases. Speed is frequency plus wavelength.', '000')]),
        ('ar','صف حركة مقذوف عند أعلى نقطة من مسار مائل لأعلى دون مقاومة الهواء: المركبة الرأسية للسرعة، المركبة الأفقية، والعجلة.',
        ['مركبة السرعة الرأسية تساوي صفرًا عند القمة.','المركبة الأفقية للسرعة تظل ثابتة.','العجلة هي عجلة الجاذبية لأسفل.'],
        [('في القمة السرعة الرأسية لحظيا بصفر والأفقية تظل كما كانت، وتظل عجلة الجاذبية متجهة إلى أسفل.', '111'),('المركبة الرأسية تصبح صفر والأفقية ثابتة لكن العجلة تختفي لحظيا.', '110'),('الرأسية تزداد في القمة والأفقية تتلاشى والعجلة لأعلى.', '000')]),
        ('en','For f(x) = x² − 4x, find its derivative, the stationary x-coordinate and the type of stationary point.',
        ['Derivative is 2x − 4 or equivalent.','Stationary point occurs at x = 2.','It is a minimum.'],
        [('The slope is twice (x minus two), which vanishes at two. The graph has a minimum there.', '111'),('The only stationary point is at x = 2. I think it is a maximum.', '010'),('My derivative is x − 4, so x = 4 is a maximum.', '000')]),
        ('ar','عند ضغط غاز مثالي في وعاء مغلق وثبات درجة الحرارة، ماذا يحدث للحجم والضغط وما العلاقة الرياضية بينهما؟',
        ['الحجم يقل.','الضغط يزداد.','يذكر أن حاصل ضرب الضغط في الحجم ثابت أو يكتب علاقة مكافئة.'],
        [('الحجم يصغر فيزيد الضغط، وحاصل ضربهما لا يتغير: P₁V₁ = P₂V₂.', '111'),('الضغط هيزيد والحجم هيقل، لكن لا أعرف القانون.', '110'),('الحجم يزيد والضغط ينقص وتبقى النسبة بينهما ثابتة.', '000')])]
    rows=[]
    for i,(lang,q,guide,answers) in enumerate(topics,1):
        for j,(text,bits) in enumerate(answers,1):
            req=dict(question=q,text=text,lang=lang,reference=' '.join(guide),criteria=[dict(label=g,points=p) for g,p in zip(guide,(2,3,4))])
            rows.append(dict(id=f'C{i}-{j}',input=req,expected=[int(y)*p for y,p in zip(bits,(2,3,4))]))
    random.Random(1903).shuffle(rows);return rows
def run():
    bank=BANK.read_bytes();rows=json.loads(bank);assert len(rows)==24
    dest=E/('concepts-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S'));dest.mkdir()
    with (dest/'rows.jsonl').open('x',encoding='utf8') as out:
        for row in rows:
            start=time.monotonic();row['exact']=False
            try:
                res=requests.post('http://127.0.0.1:3011/api/mark',json=row['input'],timeout=150);res.raise_for_status();r=res.json()
                assert not r['from_cache'] and r['route']['provider']=='local' and all(c['method']=='model' for c in r['criteria'])
                row.update(result=r,exact=row['expected']==[x['awarded'] for x in r['criteria']])
            except Exception as e:row['error']=str(e)
            row['seconds']=round(time.monotonic()-start,3);out.write(json.dumps(row,ensure_ascii=False)+'\n');out.flush()
    secs=sorted(r['seconds'] for r in rows)
    data=dict(n=len(rows),run=dest.name,sha256=hashlib.sha256(bank).hexdigest(),median_seconds=round(statistics.median(secs),3),p95_seconds=secs[math.ceil(len(rows)*.95)-1],exact=sum(r['exact'] for r in rows),failed=sum('error' in r for r in rows))
    (dest/'summary.json').write_text(json.dumps(data,indent=2));print(data)
    if not (E/'concepts_summary.json').exists():(E/'concepts_summary.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':
    if '--prepare' in sys.argv:
        with BANK.open('x',encoding='utf8') as f:json.dump(cases(),f,ensure_ascii=False,indent=2)
        print('Fixed 24 explanations',hashlib.sha256(BANK.read_bytes()).hexdigest())
    else:run()
