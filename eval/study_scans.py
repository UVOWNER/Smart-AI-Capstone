"""Record the geometry and quality of each output; no assumptions about human readability."""
import json, time, statistics, sys, math, os
from pathlib import Path
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rag.scanner import scan_document_bytes
from rag.quality import analyze_quality_bytes

def main():
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(3)
    files=sorted((ROOT/'datasets/scan_photos').glob('*.jpg'))
    orig={x['file'] for x in json.loads((ROOT/'eval/results/scan_results.json').read_bytes())['samples']}
    rows=[]
    for p in files:
        row={'file':p.name,'in_original_30':p.name in orig,'valid_geometry':False,'returned':False,'quality':False,'found':False}
        try:
            out,m=scan_document_bytes(p.read_bytes(),enhance=True)
            q=analyze_quality_bytes(out)
            corners=m['corners']
            valid=bool(corners and len(set(map(tuple,corners)))==4 and cv2.isContourConvex(np.float32(corners)))
            row.update(returned=True,valid_geometry=valid,quality=q['ok'],pre_filter=m['quality']['ok'],found=m['found'],method=m['method'],
                       sharpness=q['sharpness_laplacian'],warnings=q['warnings'],ms=m['latency_ms'],corners=corners)
        except Exception as ex:row.update(error=str(ex))
        rows.append(row)
    counts={k:sum(bool(x.get(k)) for x in rows) for k in ('found','valid_geometry','quality','returned','pre_filter')}
    times=sorted(x['ms'] for x in rows if 'ms' in x)
    report={'n':len(rows),**counts,'median_ms':round(statistics.median(times),1),'p95_ms':times[math.ceil(.95*len(times))-1],'rows':rows}
    dest=ROOT/'eval/exhibition/scan.json'
    dest.with_suffix('.tmp').write_text(json.dumps(report,indent=2));dest.with_suffix('.tmp').replace(dest)
    print({k:v for k,v in report.items() if k!='rows'})
    print('Check these pages manually:',[r['file'] for r in rows if not r['valid_geometry'] or not r['quality']][:15])

if __name__=='__main__': main()
