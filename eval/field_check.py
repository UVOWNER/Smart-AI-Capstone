"""Record a physical capture or a labelled file control. Never operate the feeder.
HTTPS transfer requires a separate explicit command, destination and confirmation.
"""
import argparse, datetime as dt, json, time, sys, getpass, hashlib
from pathlib import Path
from urllib.parse import urlsplit
import requests

ROOT=Path(__file__).resolve().parents[1]
LOGS=ROOT/'runtime'/'field'
LOCAL='http://127.0.0.1:3011'
def measure(condition,photo=None):
    start=time.monotonic()
    if photo is None:
        camera=requests.get(LOCAL+'/capture?quality=max&rotate=180',timeout=60)
        camera.raise_for_status();photo_bytes=camera.content
    else:photo_bytes=photo.read_bytes()
    result=requests.post(LOCAL+'/api/scan',files={'image':('test.jpg',photo_bytes,'image/jpeg')},data={'enhance':1,'mode':'color'},timeout=45)
    result.raise_for_status();m=json.loads(result.headers['x-scan-meta']);q=m['quality']
    record=dict(time=dt.datetime.now().astimezone().isoformat(timespec='milliseconds'),source='esp32' if photo is None else 'file',condition=condition,
        sharpness=q['sharpness_laplacian'],brightness=q['mean_brightness'],ink=q['ink_ratio'],corners=m['found'],
        passed=q['ok'] and not m.get('recovered',False),elapsed_ms=round((time.monotonic()-start)*1000),sha256=hashlib.sha256(photo_bytes).hexdigest())
    LOGS.mkdir(exist_ok=True,parents=True)
    with (LOGS/'measurements.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(record)+'\n')
    print(json.dumps(record,indent=2));print('Log:',LOGS/'measurements.jsonl');return record

def payload(record):
    if record['source']!='esp32':raise ValueError('Select a real ESP32 calibration reading.')
    return {'project':'19-310','time':dt.datetime.fromisoformat(record['time']).isoformat(),
            **{k:float(record[k]) for k in ['sharpness','brightness','ink','elapsed_ms']},
            **{k:bool(record[k]) for k in ['corners','passed']}}

def send_last():
    rows=[json.loads(s) for s in (LOGS/'measurements.jsonl').read_text('utf8').splitlines()]
    msg=payload(rows[-1]);print('Proposed calibration data:',json.dumps(msg,indent=2))
    url=getpass.getpass('School-approved HTTPS receiver URL (hidden, never saved): ').strip()
    address=urlsplit(url)
    if address.scheme!='https' or not address.hostname or address.username or address.password:raise ValueError('Use an HTTPS receiver with no embedded user credentials.')
    if input('Type SEND to transmit these eight fields to '+address.hostname+': ').strip()!='SEND':return
    res=requests.post(url,json=msg,timeout=15,allow_redirects=False)
    if not 200<=res.status_code<300:raise RuntimeError('Receiver did not acknowledge the request.')
    receipt={'sent_at':dt.datetime.now().astimezone().isoformat(),'http_status':res.status_code,'measurement':msg}
    with (LOGS/'receipts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(receipt)+'\n')
    print('HTTP acknowledgement logged. Verify the same timestamp on the receiving dashboard.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--condition',choices=['clear','blur','blank','dark','bright']);g.add_argument('--send-last',action='store_true');ap.add_argument('--file',type=Path)
    args=ap.parse_args()
    try:
        if args.send_last:send_last()
        else:measure(args.condition,args.file)
    except (OSError,ValueError,RuntimeError,KeyError,IndexError) as ex:
        sys.exit('No confirmed transfer. Verify the last ESP32 reading and approved HTTPS receiver.' if args.send_last else 'Measurement failed. Check START_EXHIBITION, camera network and input.')
