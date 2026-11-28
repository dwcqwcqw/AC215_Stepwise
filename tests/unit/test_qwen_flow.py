from copy import deepcopy
import pytest
from shared import qwen_flow as flow
from test_assessment import fixture,ESSAY


def scoring(scores=None):
    return {'mode':'qwen_numeric_finetuned','model':'Qwen/Qwen3.5-0.8B',
            'scores':scores or dict.fromkeys(flow.CRITERIA,6.5),'target_blind':True,
            'actual_encoder_finetune_selected':True}


def feedback_fixture():
    _,context=fixture();value={'overall_feedback':'The essay gives a clear position. Explain the benefit of public transport with a concrete example.', 'criteria':{}}
    for code in flow.CRITERIA:
        refs=[c for c in context['chunks'] if c['criterion']==code]
        value['criteria'][code]={'title':'Develop concrete support','rationale':'This passage explains the position, and a concrete example would develop its reasoning.',
            'higher_band_gap':'Develop the reasoning with a relevant concrete example.',
            'next_step':'Add a specific example showing the practical effect.','essay_evidence_id':'E001',
            'standard_id':refs[0]['chunk_id'],'examples':[
                {'before_evidence_id':'E001','after':'Public transit connects residents to employers across the city.',
                 'reason':'The sentence makes the scope of the connection explicit.','kind':'refinement'},
                {'before_evidence_id':'E002','after':'Reliable buses reduce commuting costs by replacing private car journeys.',
                 'reason':'The added phrase explains how the savings occur.','kind':'correction'}],
            'subcriteria':{c['subcriterion_id']:{'judgment':'develop','explanation':'Explain this point with concrete support.','essay_evidence_id':'E001'} for c in refs if c['kind']=='subcriterion'}}
    return context,value


def test_fixed_scores_and_verbatim_evidence_survive_materialization():
    context,value=feedback_fixture();result=flow.materialize_feedback(value,'Question',ESSAY,context,scoring())
    assert [c['score'] for c in result['criteria']]==[6.5]*4
    assert result['overall_band']==6.5
    assert all(c['essay_quote'] in ESSAY for c in result['criteria'])
    assert sum(len(c['subcriteria']) for c in result['criteria'])==20
    assert result['overall_feedback']==value['overall_feedback']
    assert all(len(c['examples'])==2 and len({e['before'] for e in c['examples']})==2 for c in result['criteria'])
    assert all(e['before'] in ESSAY and e['reason'] for c in result['criteria'] for e in c['examples'])
    value['criteria']['TR']['score']=9
    with pytest.raises(ValueError,match='cannot contain'):flow.materialize_feedback(value,'Question',ESSAY,context,scoring())


def test_duplicate_original_is_rejected_and_single_sentence_draft_still_works():
    context,value=feedback_fixture()
    value['criteria']['TR']['examples'][1]['before_evidence_id']='E001'
    with pytest.raises(ValueError,match='distinct originals'):
        flow.materialize_feedback(value,'Question',ESSAY,context,scoring())
    for card in value['criteria'].values():
        card['examples']=card['examples'][:1]
    result=flow.materialize_feedback(value,'Question',ESSAY.split('.')[0]+'.',context,scoring())
    assert all(len(c['examples'])==1 for c in result['criteria'])


def test_cross_criterion_rubric_reference_is_rejected():
    context,value=feedback_fixture()
    value['criteria']['TR']['standard_id']=value['criteria']['GRA']['standard_id']
    with pytest.raises(ValueError,match='Cross-criterion'):flow.materialize_feedback(value,'Question',ESSAY,context,scoring())


def test_reference_revision_is_bounded_target_blind_and_returns_last_checked_essay(monkeypatch):
    context,_=feedback_fixture();monkeypatch.setattr(flow,'assessment_context',lambda _:context)
    requests=[];scorer_inputs=[];explained=[]
    essays=['First version argument. '*100,'Last version argument. '*100]
    def write(system,payload,schema,temperature):
        requests.append(deepcopy(payload));essay=essays[len(requests)-1]
        return {'essay':essay,'position_sentence':essay[:23].strip(),'requirement_notes':[]},{'model':'test'}
    def check(prompt,essay):
        scorer_inputs.append((prompt,essay));return scoring(dict.fromkeys(flow.CRITERIA,4.))
    def explain(prompt,essay,result,context,progress):
        explained.append((essay,deepcopy(result)));return {'criteria':[]}
    monkeypatch.setattr(flow,'generate',write);monkeypatch.setattr(flow,'research_score',check)
    monkeypatch.setattr(flow,'explain_scores',explain)
    requirements={'prompt':'Should transport be public?','target_band':8.,'source_essay':ESSAY,'position':'','ideas':''}
    result=flow.generate_essay(requirements)
    assert len(requests)==len(scorer_inputs)==2
    assert scorer_inputs==[(requirements['prompt'],e) for e in essays]
    assert 'revision' not in requests[0] and requests[1]['revision']['previous_essay']==essays[0]
    assert result['essay']==essays[-1]==explained[0][0]
    assert result['revision_history'][-1]['scores']==result['evaluation']['scores']
    assert not result['target_within_half_band_each_criterion']


def test_unchanged_revision_is_retried_before_scoring(monkeypatch):
    context,_=feedback_fixture();monkeypatch.setattr(flow,'assessment_context',lambda _:context)
    initial='First version argument. '*100
    changed='A more specific argument. '*75
    replies=iter((initial,initial.replace('. ','.  '),changed))
    checks=[];writes=[]
    def write(system,payload,schema,temperature):
        writes.append(deepcopy(payload))
        essay=next(replies)
        return {'essay':essay,'position_sentence':essay.split('.')[0],'requirement_notes':[]},{}
    def check(prompt,essay):
        checks.append(essay)
        return scoring(dict.fromkeys(flow.CRITERIA,4.))
    monkeypatch.setattr(flow,'generate',write);monkeypatch.setattr(flow,'research_score',check)
    monkeypatch.setattr(flow,'explain_scores',lambda *args:{})
    result=flow.generate_essay({'prompt':'Should transport be public?','target_band':8.,'source_essay':ESSAY})
    assert checks==[initial,changed]
    assert len(writes)==3 and writes[-1]['revision']['previous_essay']==initial
    assert 'validation_repair' in writes[-1]
    assert result['essay']==changed and len(result['revision_history'])==2


def test_quality_gate_rejects_old_generative_or_frozen_models():
    v=scoring();v['mode']='trained_research_scorer'
    with pytest.raises(flow.ResearchModelUnavailable):flow.validate_qwen_result(v)
    v=scoring();v['actual_encoder_finetune_selected']=False
    with pytest.raises(flow.ResearchModelUnavailable):flow.validate_qwen_result(v)


def test_half_band_mean_rounding_uses_half_up():
    assert flow.score_summary([6.,6.,6.5,6.5])['overall_band']==6.5
    assert flow.score_summary([6.5,6.5,7.,7.])['overall_band']==7.


def test_half_band_feedback_uses_adjacent_official_descriptors():
    context,_=feedback_fixture()
    selected=flow.selected_context(context,dict.fromkeys(flow.CRITERIA,6.5))
    for code in flow.CRITERIA:
        bands={c['band'] for c in selected['chunks'] if c['criterion']==code and c['kind']=='band_descriptor'}
        assert bands=={6,7}


def test_context_limit_is_a_clear_input_error_in_both_api_modes(monkeypatch):
    from services.api import main
    from fastapi.testclient import TestClient
    from shared.research_scorer import ResearchInputTooLong
    from shared.progress import events
    import json
    def too_long(*args,**kwargs):raise ResearchInputTooLong('Please shorten this essay to fit the scoring context.')
    monkeypatch.setattr(main,'assess_request',too_long)
    with TestClient(main.app) as client:
        response=client.post('/api/feedback',json={'prompt':'Should transport be public?','essay':'This is a long essay about the topic.'})
    assert response.status_code==422
    assert 'shorten' in response.json()['detail']
    messages=[json.loads(line) for line in events(too_long)]
    assert messages[-1]['type']=='error' and 'shorten' in messages[-1]['detail']

@pytest.mark.parametrize(('selected','scores','expected'), [
    ('5.5-6.5', 5.5, True), ('5.5-6.5', 7.0, False),
    ('6.5-7.5', 7.5, True), ('7.5+', 7.0, False), ('7.5+', 8.0, True),
])
def test_range_checks_independent_overall_and_retries_when_needed(monkeypatch, selected, scores, expected):
    context,_=feedback_fixture()
    monkeypatch.setattr(flow,'assessment_context',lambda _:context)
    written=[]
    def write(system,payload,schema,temperature):
        essay=f'Version {len(written)} presents an argument. ' * 80
        written.append((system,deepcopy(payload)))
        return {'essay':essay,'position_sentence':f'Version {len(written)-1} presents an argument.', 'requirement_notes':[]},{}
    monkeypatch.setattr(flow,'generate',write)
    monkeypatch.setattr(flow,'research_score',lambda prompt,essay:scoring(dict.fromkeys(flow.CRITERIA,scores)))
    monkeypatch.setattr(flow,'explain_scores',lambda *args:{})
    request={'prompt':'Should transport be public?','target_band':7.,'target_range':selected,'source_essay':ESSAY}
    if not expected:
        with pytest.raises(flow.ModelUnavailable,match='outside your selected range'):
            flow.generate_essay(request)
        assert len(written)==2
        return
    result=flow.generate_essay(request)
    assert result['within_target_range'] is expected
    assert len(written)==(1 if expected else 2)
    assert result['revision_history'][-1]['overall_band']==scores
    assert 'inclusive range' in written[0][0]
