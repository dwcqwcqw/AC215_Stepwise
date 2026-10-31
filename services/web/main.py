"""Same-origin frontend gateway; the browser never connects directly to the vector DB."""
import os
from pathlib import Path
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import Response, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title='Stepwise Web')
STATIC = Path(__file__).parent/'static'
app.mount('/static',StaticFiles(directory=STATIC),name='static')

@app.get('/')
def home(): return FileResponse(STATIC/'index.html')

@app.get('/research.html')
def research(): return FileResponse(STATIC/'research.html')

@app.get('/research-example.json')
def research_example(): return FileResponse(STATIC/'research-example.json')

@app.get('/health')
def health(): return {'status':'ok'}

@app.api_route('/api/{path:path}',methods=['GET','POST'])
async def proxy(path: str,request: Request):
    client=httpx.AsyncClient(timeout=600)
    try:
        target = '/ready' if path == 'ready' else f'/api/{path}'
        try:
            outgoing=client.build_request(request.method,os.getenv('API_URL','http://api:8000')+target,content=await request.body(),headers={'content-type':'application/json'})
            result=await client.send(outgoing,stream=True)
            request_headers = {}
            if request_id := result.headers.get('x-request-id'):
                request_headers['X-Request-ID'] = request_id
            if 'application/x-ndjson' in result.headers.get('content-type',''):
                async def chunks():
                    try:
                        async for chunk in result.aiter_bytes():yield chunk
                    finally:
                        await result.aclose();await client.aclose()
                return StreamingResponse(chunks(),status_code=result.status_code,media_type='application/x-ndjson',headers={'Cache-Control':'no-store, no-transform','X-Accel-Buffering':'no',**request_headers})
            await result.aread()
            await result.aclose();await client.aclose()
            return Response(result.content,status_code=result.status_code,media_type='application/json',headers=request_headers)
        except httpx.HTTPError:
            await client.aclose()
            return Response('{"detail":"The API is unavailable. Please check the running containers."}',status_code=503,media_type='application/json')
    except Exception:
        await client.aclose()
        raise
