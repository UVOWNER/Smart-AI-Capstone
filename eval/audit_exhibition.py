"""Offline audit of the completed trials. This script makes no model requests."""
from pathlib import Path
import json, csv, re, statistics, hashlib, math, sys
from collections import Counter
import numpy as np
import cv2
from rapidfuzz.distance import Levenshtein

ROOT=Path(__file__).resolve().parents[1]; E=ROOT/'eval/exhibition'; ORIGINAL=ROOT/'EXHIBITION_PACKAGE'/'Evidence'
REPORT=ROOT/'runtime'/'audit' if '--verify' in sys.argv else ORIGINAL
REPORT.mkdir(parents=True,exist_ok=True)
def read(name):return json.loads((E/(name+'.json')).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def timing(values):
    vs=sorted(values);return {'median':round(statistics.median(vs),3),'p95':vs[math.ceil(.95*len(vs))-1],'mean':round(statistics.mean(vs),3)}
def table(name,rows):
    with (REPORT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def check_marking(name,bank,n):
    summary=read(name);assert summary['sha256']==sha(E/(bank+'.json'))
    if name!='model_only':assert summary['marking_code']==sha(ROOT/'rag/marking.py')
    cases={row['id']:row for row in read(bank)}
    rows=[json.loads(s) for s in (E/summary['run']/'rows.jsonl').read_bytes().splitlines()]
    assert len(rows)==len(cases)==n==len({r['id'] for r in rows})
    assert len({c['input']['question'] for c in cases.values()})==n
    results=[];dif=[];all4=correct=failed=review=retries=overrides=0
    for row in rows:
        item=cases[row['id']];req=item['input'];given=row['input']
        assert row['expected']==item['expected'] and row['kind']==item['kind']
        assert all(given[k]==req[k] for k in ('question','text','reference','lang'))
        assert [(c['label'],c['points']) for c in given['criteria']]==[(c['label'],c['points']) for c in req['criteria']]
        if name!='model_only':assert [c['check'] for c in given['criteria']]==['model','model','number','unit']
        expr=req['reference'].split(';')[-1];a,b,z=map(int,re.findall('[0-9]+',expr));assert z==(a*b if '×' in expr else a-b if '−' in expr else a/b)
        want=sum(item['expected']);actual=None;awards=[];methods=[]
        if 'error' in row:failed+=1
        else:
            r=row['result'];assert not r['from_cache'] and r['route']['provider']=='local'
            awards=[c['awarded'] for c in r['criteria']];assert len(awards)==4 and all(v in (0,p) for v,p in zip(awards,[3,2,3,2]))
            methods=[c.get('method','model') for c in r['criteria']]
            actual=sum(awards);assert actual==r['score']==row['prediction']
            dif.append(abs(want-actual));review+=r['needs_review'];retries+=r['retried']
            overrides+=any('model_vote' in c and c['model_vote']!=bool(c['awarded']) for c in r['criteria'])
        assert (actual==want)==row['exact'];correct+=actual==want;all4+=awards==item['expected']
        results.append(dict(id=item['id'],category=item['kind'],language=req['lang'],question=req['question'],reference=req['reference'],response=req['text'],
            expected=want,observed=actual,key=str(item['expected']),awards=str(awards),methods=' / '.join(methods),exact=actual==want,seconds=row['seconds'],error=row.get('error','')))
    times=timing([r['seconds'] for r in results]);assert (correct,failed,times['p95'])==(summary['exact'],summary['failed'],summary['p95_seconds'])
    assert abs(times['median']-summary['median_seconds'])<=.006
    table(name,results)
    return dict(n=n,exact=correct,all4=all4,failed=failed,review=review,retries=retries,overrides=overrides,mae=round(statistics.mean(dif),3),**times,
        groups={grp:[sum(r['exact'] for r in results if r['category']==grp),sum(r['category']==grp for r in results)] for grp in sorted({x['category'] for x in results})},
        languages={lang:[sum(r['exact'] for r in results if r['language']==lang),sum(r['language']==lang for r in results)] for lang in ('en','ar')})
def handwriting(lang):
    def norm(s):
        if lang=='ar':
            s=re.sub('[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]','',s)
            s=re.sub('[إأآٱ]','ا',s).replace('ى','ي').replace('ة','ه')
        else:s=s.lower()
        return ' '.join(re.sub(r'[^\w\s]',' ',s).split())
    d=read('lines_'+lang);dataset=ROOT/'datasets'/('ocr_'+lang);rows=d['rows']
    refs={Path(x['image_path']).name:norm(x['gt']) for x in json.loads((dataset/'manifest_n60_s42.json').read_bytes())}
    assert len(rows)==len(refs)==len({r['sha256'] for r in rows})==60
    for r in rows:
        assert refs[r['file']]==r['ref'] and sha(dataset/r['file'])==r['sha256']
        assert Levenshtein.distance(r['ref'],norm(r['prediction']))==r['edits']
    edits=sum(r['edits'] for r in rows);chars=sum(len(r['ref']) for r in rows);assert (edits,chars)==(d['edits'],d['characters'])
    return dict(n=len(rows),edits=edits,characters=chars,unique_text=len(set(refs.values())),exact_lines=sum(r['edits']==0 for r in rows),score=round(100*(1-edits/chars),2),**timing([r['s'] for r in rows]))
def audit():
    out={k:check_marking(k,bank,n) for k,bank,n in [('model_only','controlled',100),('marking','controlled',100),('transfer_summary','transfer',36)]}
    c=read('concepts_summary');key={r['id']:r for r in read('concepts')}
    assert c['sha256']==sha(E/'concepts.json')
    rs=[json.loads(r) for r in (E/c['run']/'rows.jsonl').read_bytes().splitlines()]
    assert len(key)==len(rs)==len({r['id'] for r in rs})==24
    scores=[]
    for r in rs:
        req=key[r['id']];assert req['input']==r['input'] and req['expected']==r['expected']
        pred=r.get('result',{});awards=[c['awarded'] for c in pred.get('criteria',[])]
        if pred:assert all(c['method']=='model' for c in pred['criteria']) and not pred['from_cache'] and pred['route']['provider']=='local'
        scores.append(dict(id=r['id'],language=req['input']['lang'],question=req['input']['question'],reference=req['input']['reference'],response=req['input']['text'],key=str(req['expected']),awards=str(awards),exact=req['expected']==awards,flagged=bool(pred.get('needs_review')),seconds=r['seconds']))
    table('explanations',scores);assert c['exact']==sum(s['exact'] for s in scores)
    out['concepts']=dict(n=len(scores),exact=c['exact'],review=sum(s['flagged'] for s in scores),**timing([s['seconds'] for s in scores]),
        languages={l:sum(s['exact'] for s in scores if s['language']==l) for l in ('en','ar')})
    for lang in ('en','ar'):out[lang]=handwriting(lang)
    scans=read('scan')['rows'];assert len(scans)==len({r['file'] for r in scans})==155
    assert all((ROOT/'datasets/scan_photos'/x['file']).exists() for x in scans)
    valid=sum(len(set(map(tuple,r.get('corners') or [])))==4 and cv2.isContourConvex(np.float32(r['corners'])) for r in scans)
    out['scan']=dict(n=len(scans),valid=valid,quality=sum(r['quality'] for r in scans),**timing([r['ms'] for r in scans]))
    q=read('quality')['rows'];assert Counter(x['type'] for x in q)=={'sharp':15,'blur':15,'blank':15}
    out['quality']={}
    for t in ('sharp','blur','blank'):
        group=[r['quality'] for r in q if r['type']==t];k=sum(r['ok'] if t=='sharp' else not r['ok'] and r['is_blank' if t=='blank' else 'is_blurry'] for r in group)
        out['quality'][t]={'correct':k,'min':min(x['sharpness_laplacian'] for x in group),'max':max(x['sharpness_laplacian'] for x in group)}
    d=read('paper');rows=d['rows'];assert len(rows)==12==len({sha(E/'practice'/(row['id']+'.jpg')) for row in rows})
    key={r['id']:sum(r['expected']) for r in read('controlled')}
    for r in rows:
        assert key[r['id']]==r['expected'];assert (r.get('result',{}).get('score')==r['expected'])==r['exact']
        if 'result' in r:assert not r['result']['from_cache'] and r['result']['route']['provider']=='local'
    out['paper']=dict(n=12,exact=sum(r['exact'] for r in rows),failed=sum('error' in r for r in rows),**timing([x['s'] for x in rows]))
    table('rendered_sheets',[dict(id=r['id'],question=r['input']['question'],rendered=r['input']['text'],transcription=r.get('ocr',{}).get('text'),expected=r['expected'],observed=r.get('result',{}).get('score'),seconds=r['s'],error=r.get('error','')) for r in rows])
    rows=read('textbook')['rows'];assert len(rows)==6 and all(not x['response']['from_cache'] for x in rows)
    for x in rows:
        r=x['response'];assert set(r['citation_ids'])<={a['ref'] for a in r['sources']}
    out['tutor']=dict(n=len(rows),abstained=sum(x['response']['abstained'] for x in rows),**timing([x['s'] for x in rows]))
    packs={}
    for bank in ('controlled','transfer','concepts'):
        pack=read(bank)
        for row in pack:
            checks=['model']*3 if bank=='concepts' else ['model','model','number','unit']
            for c,check in zip(row['input']['criteria'],checks):c['check']=check
        packs[bank]=pack
    (REPORT/'rubrics.json').write_text(json.dumps(packs,ensure_ascii=False,indent=2),encoding='utf8')
    table('handwriting_counts',[dict(dataset=ds,case=i+1,normalized_characters=len(r['ref']),edits=r['edits'],exact=r['edits']==0,seconds=r['s']) for code,ds in [('en','IAM'),('ar','KHATT')] for i,r in enumerate(read('lines_'+code)['rows'])])
    table('scanner_counts',[dict(case=i+1,found=r['found'],valid=r['valid_geometry'],quality=r['quality'],ms=r['ms']) for i,r in enumerate(scans)])
    table('quality_controls',[dict(case=i+1,condition=r['type'],passed=r['quality']['ok'],expected_pass=r['type']=='sharp',sharpness=r['quality']['sharpness_laplacian'],brightness=r['quality']['mean_brightness'],ink=r['quality']['ink_ratio']) for i,r in enumerate(q)])
    (REPORT/'verified.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    if '--verify' in sys.argv:
        for file in ['verified.json','rubrics.json','model_only.csv','marking.csv','transfer_summary.csv','explanations.csv','rendered_sheets.csv','handwriting_counts.csv','scanner_counts.csv','quality_controls.csv']:
            assert (REPORT/file).read_bytes()==(ORIGINAL/file).read_bytes(), 'Evidence has changed: '+file
        print('PASS: all ten evidence files match a fresh calculation from local records.')
        for k in ['concepts','model_only','marking','transfer_summary','paper']:
            r=out[k];print(f"{k:20} {r['exact']:3} / {r['n']:3}    median {r['median']:.3f} s    p95 {r['p95']:.3f} s")
        print('Valid scan geometries:',valid,'/ 155.  Quality controls:',sum(r['correct'] for r in out['quality'].values()),'/ 45.')
        print('Normalized handwriting characters: English',out['en']['score'],'%, Arabic',out['ar']['score'],'%.')
        print('Saved experimental results only. No hardware or model call was made.')
    else:print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':audit()
