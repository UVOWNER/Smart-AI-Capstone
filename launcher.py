"""Smart Study exhibition supervisor. Only owns the processes it starts."""
import argparse, json, os, socket, subprocess, sys, time, urllib.request, webbrowser, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'runtime'
URL = 'http://127.0.0.1:3011'
INFER = 'http://127.0.0.1:11435'
STOP = STATE / 'stop'
RELOAD = STATE / 'reload'
READY = STATE / 'ready'
PORTS = (3011,8011,11435)
children = {}
def request(url, data=None, timeout=3):
    req=urllib.request.Request(url,data=json.dumps(data).encode() if data is not None else None,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.load(r)

def prepare():
    for p in ['runtime/logs','runtime/tmp','cache/hf/st','cache/ai_responses','runtime/home']:
        (ROOT/p).mkdir(parents=True,exist_ok=True)
    os.environ.update(OLLAMA_MODELS=str(ROOT/'ollama_models'), OLLAMA_HOST='127.0.0.1:11435', OLLAMA_URL=INFER,
        OLLAMA_FLASH_ATTENTION='1',OLLAMA_KV_CACHE_TYPE='q4_0',OLLAMA_GPU_OVERHEAD='268435456',OLLAMA_NO_CLOUD='1',
        OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_KEEP_ALIVE='30m',OLLAMA_NUM_CTX='8192',
        RAG_URL='http://127.0.0.1:8011',PORT='3011',AI_PROVIDER='edge_only',EXHIBITION='1',
        HF_HOME=str(ROOT/'cache/hf'),SENTENCE_TRANSFORMERS_HOME=str(ROOT/'cache/hf/st'),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
        TEMP=str(STATE/'tmp'),TMP=str(STATE/'tmp'),TORCH_HOME=str(ROOT/'cache/torch'),
        CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),NO_PROXY='127.0.0.1,localhost',XDG_CACHE_HOME=str(ROOT/'cache'))

def start(name):
    commands={'models':[ROOT/'tools/ollama/ollama.exe','serve'],
              'ai':[ROOT/'.venv/Scripts/python.exe','-u','-m','uvicorn','rag.app:app','--host','127.0.0.1','--port','8011','--no-access-log'],
              'gateway':[ROOT/'tools/node/node.exe','--env-file=.env','ser2.js']}
    env=os.environ.copy()
    if name=='models':
        env.update(HOME=str(STATE/'home'),USERPROFILE=str(STATE/'home'),LOCALAPPDATA=str(STATE/'home'))
    with (STATE/'logs'/f'{name}.log').open('ab') as log:
        children[name]=subprocess.Popen(commands[name],cwd=ROOT/('server' if name=='gateway' else ''),env=env,
                    stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)

def close(name):
    p=children.pop(name,None)
    if p and p.poll() is None:
        subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
        try:p.wait(timeout=8)
        except subprocess.TimeoutExpired:p.terminate()

def wait_for(url,validate,seconds=100):
    until=time.monotonic()+seconds
    last='No reply'
    while time.monotonic()<until:
        if STOP.exists():raise KeyboardInterrupt
        for name,p in children.items():
            if p.poll() is not None:raise RuntimeError(f'{name} exited. Check runtime/logs/{name}.log')
        try:
            data=request(url)
            if validate(data):return data
            last='Service not ready'
        except Exception as e:last=str(e)
        time.sleep(.5)
    raise RuntimeError(f'Timed out at {url}: {last}')

def warm_search():
    try:
        extra=request('http://127.0.0.1:8011/ready',timeout=480)
        if not extra.get('retrieved'):raise RuntimeError('Textbook search unavailable')
        print('Textbook retrieval ready.' if extra['reranker'] else 'Textbook retrieval available without reranking.',flush=True)
    except Exception as err:
        print('Textbook warm-up unavailable:',err,'Grading remains available.',flush=True)

def run(args):
    prepare()
    if args.stop or args.reload:
        (STOP if args.stop else RELOAD).touch()
        print('Request sent to this folder only.')
        return
    try:
        if request(URL+'/api/edition').get('edition')=='Smart Study Exhibition':
            print('Already running:',URL)
            if not args.headless:webbrowser.open(URL)
            return
    except Exception:pass
    for port in PORTS:
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError(f'Port {port} is occupied. No process was stopped.')
    for f in [STOP,READY,RELOAD]:f.unlink(missing_ok=True)
    try:
        print('1/3   Checking installed models ...',flush=True)
        start('models')
        names=[m['name'] for m in wait_for(INFER+'/api/tags',lambda d:'models' in d)['models']]
        if not all(any(n in m.lower() for m in names) for n in ['qwen3.5:4b','qwen3.5:9b-stem','nuqta-arabic-ocr']):raise RuntimeError('Check the exhibition models: '+', '.join(names))
        print('2/3   Loading the index and starting local services ...',flush=True)
        start('ai');start('gateway')
        info=wait_for(URL+'/api/rag/health',lambda d:d.get('rag_loaded') and d.get('num_chunks',0)>0)
        print('3/3   Model check and retrieval warm-up ...',flush=True)
        reply=request(INFER+'/api/chat',{'model':'qwen3.5:4b','messages':[{'role':'user','content':'Reply OK'}],'think':False,'stream':False,'options':{'num_predict':6,'num_ctx':8192,'num_gpu':99}},timeout=120)
        if not reply.get('message',{}).get('content'):raise RuntimeError('Vision model failed to reply')
        threading.Thread(target=warm_search,daemon=True).start()
        if not (ROOT/'App/dist/index.html').exists():raise RuntimeError('Missing built interface. Run BUILD_UI.bat')
        print(f"GRADING READY   {URL}   |   {info['num_chunks']:,} passages indexed   |   Local only",flush=True)
        print('Textbook search is warming up independently.',flush=True)
        print('Leave this window open. Use STOP_EXHIBITION.bat when finished.',flush=True)
        READY.touch()
        if not args.headless:webbrowser.open(URL)
        while not STOP.exists():
            if RELOAD.exists():
                RELOAD.unlink();READY.unlink(missing_ok=True)
                for name in ('gateway','ai'):close(name)
                for name in ('ai','gateway'):start(name)
                wait_for(URL+'/api/rag/health',lambda d:d.get('rag_loaded'))
                threading.Thread(target=warm_search,daemon=True).start();READY.touch()
            for name,p in children.items():
                if p.poll() is not None:raise RuntimeError(f'{name} exited. Check runtime/logs/{name}.log')
            time.sleep(.5)
    finally:
        READY.unlink(missing_ok=True)
        for name in list(children)[::-1]:close(name)
        STOP.unlink(missing_ok=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for option in ('headless','stop','reload'):ap.add_argument('--'+option,action='store_true')
    try:run(ap.parse_args())
    except KeyboardInterrupt:pass
