"""Live Gemini scoring, actionable revisions, targeted generation and qualitative commentary."""
import os
import time
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator, model_validator
from fastapi.responses import StreamingResponse
from shared.progress import events
from shared.retrieval import active_index, database, retrieve
from shared.assessment import assess, generate_essay
from shared.gemini import ModelUnavailable, configuration
from shared.monitoring import RequestMetricsMiddleware
from shared.research_scorer import score as research_score, ResearchModelUnavailable, ResearchInputTooLong
from shared.input_checks import UnreadableText, require_readable

app=FastAPI(title='Stepwise',version='0.3.0',description='Live rubric-grounded IELTS essay feedback and targeted model essays with qualitative commentary.')
app.add_middleware(RequestMetricsMiddleware)
Criterion=Literal['TR','CC','LR','GRA']
class RetrievalRequest(BaseModel):
    query: str=Field(min_length=5,max_length=4000)
    criterion: Criterion
    target_band: float=Field(ge=0,le=9,multiple_of=0.5)
    top_k: int=Field(default=2,ge=1,le=4)
class EssayRequest(BaseModel):
    prompt: str=Field(min_length=10,max_length=2000)
    essay: str=Field(min_length=1,max_length=15000)
    @field_validator('prompt','essay')
    @classmethod
    def content_required(cls,value):
        if not value.strip(): raise ValueError('Please enter meaningful text')
        return value.strip()
class ModelEssayRequest(BaseModel):
    target_range: Literal['5.5-6.5','6.5-7.5','7.5+'] | None = None
    prompt: str=Field(min_length=10,max_length=2000)
    target_band: float=Field(ge=4,le=9,multiple_of=0.5)
    source_essay: str=Field(default='',max_length=15000)
    position: str=Field(default='',max_length=1500)
    ideas: str=Field(default='',max_length=4000)
    @field_validator('prompt')
    @classmethod
    def nonblank_prompt(cls,value):
        if not value.strip(): raise ValueError('Please enter a meaningful question')
        return value.strip()
    @field_validator('source_essay','position','ideas')
    @classmethod
    def trim_optional(cls,value):
        return value.strip()
    @model_validator(mode='after')
    def source_or_position(self):
        if os.environ.get('STEPWISE_SCORING_FLOW')=='qwen-gemini-v1' and not self.source_essay:
            raise ValueError('Add your own original essay in step 1 before requesting a reference essay.')
        if not self.source_essay and not self.position:
            raise ValueError('Add your original essay in step 1 or enter a position.')
        return self

def readable(prompt,essay=''):
    """Return HTTP 422 with a plain message, which the browser shows as is."""
    try:require_readable(prompt,essay)
    except UnreadableText as error:raise HTTPException(422,str(error)) from error
@app.get('/health')
def health(): return {'status':'ok','milestone':'MS5','input_mode':'typed_or_pasted_text'}
@app.get('/api/ready', include_in_schema=False)
@app.get('/ready')
def ready():
    try:
        index=active_index();count=database().count(index['collection'],exact=True).count
        if count!=index['points']: raise ValueError('Index incomplete')
        scorer={}
        if os.environ.get('STEPWISE_SCORING_FLOW')=='qwen-gemini-v1':
            from shared.research_scorer import numeric_artifact_status
            scorer=numeric_artifact_status()
        return {'status':'ready','milestone':'MS5','scorer':scorer,**index,'generation':configuration(),'scoring_flow':os.environ.get('STEPWISE_SCORING_FLOW','gemini-rag')}
    except Exception as error: raise HTTPException(503,'Official rubric index unavailable; inspect pipeline logs.') from error
@app.post('/api/retrieve')
def retrieve_context(request:RetrievalRequest):
    try:return retrieve(**request.model_dump())
    except Exception as error:raise HTTPException(503,'Official rubric retrieval unavailable.') from error
@app.post('/api/research-score')
def research_scoring(request:EssayRequest):
    readable(request.prompt,request.essay)
    try:
        result = research_score(request.prompt,request.essay)
        if result.get('mode') == 'modernbert_moe_finetuned':
            from shared.qwen_flow import CRITERIA, score_summary
            result = {**result, **score_summary([result['scores'][code] for code in CRITERIA])}
        return result
    except ResearchInputTooLong as error:raise HTTPException(422,str(error)) from error
    except ResearchModelUnavailable as error:raise HTTPException(503,str(error)) from error
    except Exception as error:raise HTTPException(503,'The research scoring service is temporarily unavailable.') from error
def assess_request(prompt,essay,progress=None):
    if os.environ.get('STEPWISE_SCORING_FLOW')=='qwen-gemini-v1':
        from shared.qwen_flow import assess as evaluate
        return evaluate(prompt,essay,progress)
    return assess(prompt,essay) if progress is None else assess(prompt,essay,progress=progress)


def generate_request(requirements,progress=None):
    if os.environ.get('STEPWISE_SCORING_FLOW')=='qwen-gemini-v1':
        from shared.qwen_flow import generate_essay as write
        return write(requirements,progress)
    return generate_essay(requirements) if progress is None else generate_essay(requirements,progress)


@app.post('/api/feedback')
def feedback(request:EssayRequest):
    readable(request.prompt,request.essay)
    started=time.monotonic()
    try:
        result=assess_request(request.prompt,request.essay)
        return {'mode':'live_model_assessment',**result,'notice':result['summary'],'latency_ms':round((time.monotonic()-started)*1000)}
    except ResearchInputTooLong as error:raise HTTPException(422,str(error)) from error
    except (ModelUnavailable,ResearchModelUnavailable) as error:raise HTTPException(503,str(error)) from error
    except Exception as error:raise HTTPException(503,'Assessment evidence could not be validated; inspect the official rubric pipeline.') from error
@app.post('/api/model-essay')
def model_essay(request:ModelEssayRequest):
    readable(request.prompt,request.source_essay)
    try:return generate_request(request.model_dump())
    except ResearchInputTooLong as error:raise HTTPException(422,str(error)) from error
    except (ModelUnavailable,ResearchModelUnavailable) as error:raise HTTPException(503,str(error)) from error
    except Exception as error:raise HTTPException(503,'Model essay feedback evidence could not be validated; please retry.') from error

STREAM_HEADERS={'Cache-Control':'no-store, no-transform','X-Accel-Buffering':'no'}

@app.post('/api/feedback/stream')
def feedback_stream(request:EssayRequest):
    readable(request.prompt,request.essay)
    def operation(progress):
        started=time.monotonic()
        result=assess_request(request.prompt,request.essay,progress=progress)
        return {'mode':'live_model_assessment',**result,'notice':result['summary'],'latency_ms':round((time.monotonic()-started)*1000)}
    return StreamingResponse(events(operation),media_type='application/x-ndjson',headers=STREAM_HEADERS)

@app.post('/api/model-essay/stream')
def model_essay_stream(request:ModelEssayRequest):
    readable(request.prompt,request.source_essay)
    requirements=request.model_dump()
    return StreamingResponse(events(lambda progress:generate_request(requirements,progress)),media_type='application/x-ndjson',headers=STREAM_HEADERS)

# Mount last so API routes win and the same GKE image serves a full browser client.
if os.environ.get('STEPWISE_STATIC'):
    from fastapi.staticfiles import StaticFiles
    app.mount('/', StaticFiles(directory=os.environ['STEPWISE_STATIC'], html=True), name='site')
