"""Local Linux lifecycle/configuration for the existing authenticated inference_http.

Reuses downloaded weights and the original model identity. No model downloads,
analysis containers, database changes or vector-index reconstruction.
"""
from __future__ import annotations
import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
import urllib.request
import urllib.error

PROJECT=Path(__file__).resolve().parents[1]
STATE=PROJECT/'runtime/local-docker-test/inference'
PYTHON=Path('/home/ytz/bioagent-bge-env/bin/python')
URL='http://127.0.0.1:18084'


def configure():
    STATE.mkdir(parents=True,exist_ok=True)
    token=STATE/'service-token'
    if not token.exists():
        with token.open('x') as stream:
            stream.write(secrets.token_urlsafe(32))
        token.chmod(0o600)
    config=json.loads((PROJECT/'runtime/website-local/memory-models.json').read_text())
    def linux(value):
        return '/mnt/'+value[0].lower()+value[2:].replace('\\','/') if len(value)>2 and value[1]==':' else value
    os.environ.update(BIOAGENT_MODEL_SERVICE_TOKEN=token.read_text(),BIOAGENT_INFERENCE_PROFILE='real',
        BIOAGENT_BGE_MODEL_DIR=linux(config['embedding_path']),BIOAGENT_RERANKER_MODEL_DIR=linux(config['reranker_path']),
        BIOAGENT_EMBEDDING_MODEL_ID=config['embedding_model_id'],BIOAGENT_INFERENCE_DEVICE='cpu',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
        CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    return token.read_text()


def profile(token):
    request=urllib.request.Request(URL+'/v1/profile',headers={'Authorization':'Bearer '+token})
    with urllib.request.urlopen(request,timeout=3) as response:
        return json.load(response)


def ensure_service():
    token=configure()
    try:
        result=profile(token)
    except urllib.error.HTTPError as error:
        raise RuntimeError('Existing inference service rejected the configured identity') from error
    except OSError:
        log=(STATE/'service.log').open('ab')
        from inference_process import inference_environment
        process=subprocess.Popen([str(PYTHON),'-m','scripts.linux_inference','serve'],cwd=PROJECT,
            env=inference_environment(service=True),stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        log.close()
        (STATE/'supervisor.json').write_text(json.dumps({'pid':process.pid}))
        deadline=time.monotonic()+360
        while True:
            if process.poll() is not None:
                raise RuntimeError('Linux BGE exited; inspect runtime/local-docker-test/inference/service.log')
            try:
                result=profile(token)
                break
            except OSError:
                if time.monotonic()>deadline:
                    process.terminate()
                    raise RuntimeError('Linux BGE startup timed out')
                time.sleep(.5)
    if result.get('simulated') or result.get('dimension')!=1024 or result.get('model_id')!=os.environ['BIOAGENT_EMBEDDING_MODEL_ID']:
        raise RuntimeError('Linux inference identity/dimension changed')
    return token,result


def build_app():
    from inference_http import create_inference_app,InferenceSettings
    import psutil
    app=create_inference_app(InferenceSettings.from_env().model_copy(update={'timeout_seconds':120}))
    original=app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        peak_rss=peak_pss=peak_swap=0
        async def measure():
            nonlocal peak_rss,peak_pss,peak_swap
            while True:
                processes=[psutil.Process(),*psutil.Process().children(recursive=True)]
                rss=pss=swap=0
                for process in processes:
                    try:
                        memory=process.memory_full_info()
                        rss+=memory.rss
                        pss+=getattr(memory,'pss',memory.rss)
                        swap+=getattr(memory,'swap',0)
                    except psutil.NoSuchProcess:
                        pass
                peak_rss=max(peak_rss,rss);peak_pss=max(peak_pss,pss);peak_swap=max(peak_swap,swap)
                (STATE/'memory.json').write_text(json.dumps({'pid':os.getpid(),'observed_at':time.time(),
                    'rss':rss,'pss':pss,'peak_rss':peak_rss,'peak_pss':peak_pss,'peak_swap':peak_swap,
                    'available':psutil.virtual_memory().available,'cpu_threads':2,'processes':[p.pid for p in processes]}))
                if pss>6*1024**3 or psutil.virtual_memory().available<256*1024**2:
                    raise RuntimeError('Linux BGE memory budget exceeded; service stopped')
                await asyncio.sleep(.5)
        async with asyncio.TaskGroup() as group:
            monitor=group.create_task(measure())
            try:
                async with original(app):
                    yield
            finally:
                monitor.cancel()
    app.router.lifespan_context=lifespan
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('serve','check'))
    args=parser.parse_args()
    if args.command=='check':
        _,result=ensure_service()
        print(json.dumps(result))
        return
    configure()
    import uvicorn
    uvicorn.run(build_app(),host='127.0.0.1',port=18084,access_log=False,log_level='warning',proxy_headers=False)


if __name__=='__main__':
    main()
