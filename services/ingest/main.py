"""Ingest official assessment knowledge only. MS3 candidates are a separate manifest."""
import json
import re
from pathlib import Path
import httpx
import pymupdf
from shared.common import DATA, ARTIFACTS, CRITERIA, digest, jsonl, log, read_json, write_json
from shared.corpus import validate_sources

ROOT = Path(__file__).resolve().parents[2]

def collect(source, client):
    path = DATA/'raw'/source['filename']
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or (source.get('previous_sha256') and digest(path.read_bytes()) == source['previous_sha256']):
        try:
            response = client.get(source['url']); response.raise_for_status()
        except httpx.HTTPError as error:
            raise RuntimeError(
                f"Could not download {source['id']}. Download the public official PDF "
                f"from {source['url']} on an accessible connection and place it at "
                f"runtime/data/raw/{source['filename']}; its locked SHA-256 will still be checked."
            ) from error
        if not response.content.startswith(b'%PDF-') or digest(response.content) != source['sha256']:
            raise ValueError(f"Source changed: {source['id']}; audit before updating the lock.")
        temporary = path.with_suffix('.part'); temporary.write_bytes(response.content); temporary.replace(path)
    if not path.read_bytes().startswith(b'%PDF-'):
        raise ValueError(f"Not a PDF: {source['id']}")
    if digest(path.read_bytes()) != source['sha256']:
        raise ValueError(f"Source changed: {source['id']}; audit before updating the lock.")
    log('source_verified', source_id=source['id'], sha256=source['sha256'], bytes=path.stat().st_size)
    return path

def clean(text):
    return re.sub(r'[ \t]+', ' ', text or '').strip()

def record(source, page, text, task='academic_task_2', criterion='ALL', band=None, kind='assessment_detail', **extra):
    return dict(task=task, criterion=criterion, criterion_name=CRITERIA.get(criterion, 'General assessment rules'), band=band, kind=kind, text=clean(text), source_id=source['id'], source_url=source['url'], source_sha256=source['sha256'], source_title=source['id'].replace('-',' ').title(), page=page, version=source['version'], **extra)

def descriptor_statements(page, bbox, cell_text, task, code, band):
    """Use the PDF's paragraph blocks, not sentence/token windows.

    Keep qualifications with their positive feature, and retain bold limiters.
    A centre-in-cell check excludes glyphs protruding from neighbouring rows.
    The table extractor is an independent, complete-text coverage check.
    """
    rect=pymupdf.Rect(bbox); statements=[]
    for block in page.get_text('dict',clip=rect)['blocks']:
        lines=[[s for s in line['spans']
               if rect.y0 <= (s['bbox'][1]+s['bbox'][3])/2 <= rect.y1
               and rect.x0 <= (s['bbox'][0]+s['bbox'][2])/2 <= rect.x1]
               for line in block.get('lines',[])]
        spans=[s for line in lines for s in line]
        if not any(s['text'].strip() for s in spans): continue
        text=' '.join(' '.join(''.join(s['text'] for s in line).split()) for line in lines if line)
        sid=f"{'T2' if task=='academic_task_2' else 'T1'}-{code}-B{band}-S{len(statements)+1}"
        bold=[]; run=[]
        for span in spans:
            if span['flags'] & 16: run.append(span['text'].strip())
            elif run: bold.append(' '.join(run));run=[]
        if run: bold.append(' '.join(run))
        statements.append({'statement_id':sid,'text':text,
            'conditional':band<=1,
            'limiting_features':[{'limiter_id':f'{sid}-L{n}','text':feature}
                                 for n,feature in enumerate(bold,1)]})
    normalize=lambda text:' '.join(text.split())
    if not statements or normalize(' '.join(s['text'] for s in statements))!=normalize(cell_text):
        raise ValueError(f'Paragraph coverage differs from source cell: {task} {code} {band}')
    return statements

def rubric_cells(path, source):
    records=[]
    with pymupdf.open(path) as document:
        for page_no,page in enumerate(document,1):
            text=page.get_text()
            task='academic_task_2' if page_no >= 6 else 'academic_task_1' if page_no >= 2 else 'shared'
            records.append(record(source,page_no,text,task=task,kind='source_page'))
            if 'A script must fully fit' in text:
                instruction=text[text.index('A script must fully fit'):]
                records.append(record(source,page_no,instruction,task=task,kind='rating_rule'))
            for table in page.find_tables().tables:
                rows=table.extract()
                header=' '.join(x or '' for x in rows[0])
                if 'Task Response' not in header and 'Task Achievement' not in header: continue
                codes=list(CRITERIA) if 'Task Response' in header else ['TA','CC','LR','GRA']
                for row_no,row in enumerate(rows[1:],1):
                    score=re.sub(r'\s+','',row[0] or '')
                    if score not in {str(n) for n in range(10)}: continue
                    for col,code in enumerate(codes,1):
                        # Band 0 is one merged rule across all criteria in the source.
                        cell_text=row[1] if score=='0' else row[col]
                        if not clean(cell_text): raise ValueError(f'Empty descriptor {task} {score} {code}')
                        bbox=table.rows[row_no].cells[col] or table.rows[row_no].cells[1]
                        statements=descriptor_statements(page,bbox,cell_text,task,code,int(score))
                        bold=[l['text'] for s in statements for l in s['limiting_features']]
                        records.append(record(source,page_no,cell_text,task=task,criterion=code,band=int(score),kind='band_descriptor',limiting_features=bold,statements=statements))
    expected={(task,c,b) for task,codes in [('academic_task_1',['TA','CC','LR','GRA']),('academic_task_2',list(CRITERIA))] for c in codes for b in range(10)}
    observed={(x['task'],x['criterion'],x['band']) for x in records if x['kind']=='band_descriptor'}
    if observed!=expected or sum(x['kind']=='band_descriptor' for x in records)!=80: raise ValueError(f'Incomplete full rubric: {expected-observed}')
    return records

def key_criteria(path, source):
    with pymupdf.open(path) as d: pages=[p.get_text() for p in d]
    records=[record(source,1,pages[0].split('Task 1 \nTASK ACHIEVEMENT')[0],kind='rating_rule')]
    sections={
        'TR':[(2,pages[1].split('TASK RESPONSE (TR)')[1]),(3,pages[2].split('The TR criterion assesses:')[1].split('Task 1 and Task 2')[0])],
        'CC':[(3,pages[2].split('COHERENCE AND COHESION (CC)')[1])],
        'LR':[(4,pages[3].split('LEXICAL RESOURCE (LR)')[1].split('GRAMMATICAL RANGE AND ACCURACY')[0])],
        'GRA':[(4,pages[3].split('GRAMMATICAL RANGE AND ACCURACY (GRA)')[1])]}
    for code,parts in sections.items():
        for page,text in parts:
            records.append(record(source,page,text,criterion=code,kind='criterion_definition'))
            bullets=[clean(x) for x in text.split('▪')[1:] if clean(x)]
            for n,bullet in enumerate(bullets,1):
                records.append(record(source,page,bullet,criterion=code,kind='subcriterion',subcriterion_id=f'{code}-{n}'))
    if sum(x['kind']=='subcriterion' for x in records)!=20: raise ValueError('Expected all 20 official detailed assessment bullets')
    return records

def main():
    sources=read_json(ROOT/'data/sources.lock.json')['sources']; records=[]
    validate_sources(sources)
    with httpx.Client(follow_redirects=True,timeout=45,headers={'User-Agent':'Mozilla/5.0'},transport=httpx.HTTPTransport(retries=1)) as client:
        for source in sources:
            path=collect(source,client)
            if source['kind']=='band_descriptors': records+=rubric_cells(path,source)
            elif source['kind']=='key_criteria': records+=key_criteria(path,source)
            else: raise ValueError(f"Unsupported official source kind: {source['kind']}")
    jsonl(DATA/'processed/rubric_cells.jsonl',records)
    receipts=[{k:s[k] for k in ['id','url','sha256','filename','role','version']} for s in sources]
    statement_count=sum(len(x.get('statements',[])) for x in records)
    manifest={'snapshot_id':digest(json.dumps(receipts,sort_keys=True).encode())[:16],'sources':receipts,'rubric_records':len(records),'descriptor_cells':80,'task2_descriptor_cells':40,'descriptor_statements':statement_count,'task2_descriptor_statements':sum(len(x.get('statements',[])) for x in records if x['task']=='academic_task_2'),'subcriteria':20,'training_candidates_loaded':0,'scope':'All band rules 0–9 for both tasks indexed; scoring constrained to Task 2 and shared rules.'}
    write_json(DATA/'processed/manifest.json',manifest);write_json(ARTIFACTS/'data_quality.json',manifest)
    log('ingest_complete',**manifest)

if __name__=='__main__': main()
