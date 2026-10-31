import hashlib
import json
import random
import pytest
from ms3.subset import select, apply


def rows():
    return [{'id':str(i),'labels':{'TR':1 if i==0 else 4+i%6,
            'CC':2 if i==1 else 4+i%5,'LR':4+i%6,'GRA':4+(i//2)%6}}
            for i in range(180)]


def test_subset_is_stable_and_covers_each_criterion_band():
    pool=rows()
    a,report=select(pool,120)
    shuffled=pool.copy();random.Random(19).shuffle(shuffled)
    assert select(shuffled,120)==(a,report)
    assert len(a)==120 and len({r['id'] for r in a})==120
    assert {'0','1'} <= {r['id'] for r in a}
    for c,counts in report['pool_criterion_band_counts'].items():
        assert all(report['selected_criterion_band_counts'][c].get(k,0)>=min(8,n) for k,n in counts.items())


def test_insufficient_size_rejected():
    with pytest.raises(ValueError,match='too small'):
        select(rows(),2)


def test_apply_checks_plan_and_preserves_heldout_bytes(tmp_path):
    content=''.join(json.dumps(r)+'\n' for r in rows())
    (tmp_path/'train.jsonl').write_text(content)
    for name in ['validation','test']:(tmp_path/(name+'.jsonl')).write_text('frozen '+name+'\n')
    (tmp_path/'audit.json').write_text(json.dumps({'counts':{'train':180,'validation':1,'test':1}}))
    config={'train_limit':120,'seed':215,'training_subset':{
        'pool_sha256':hashlib.sha256(content.encode()).hexdigest(),'minimum_per_band':8}}
    selected,_=select(rows(),120)
    config['expected_training_sha256']=hashlib.sha256(''.join(json.dumps(r)+'\n' for r in selected).encode()).hexdigest()
    report=apply(tmp_path,config)
    assert report['selected_records']==120
    assert (tmp_path/'validation.jsonl').read_text()=='frozen validation\n'
    assert (tmp_path/'test.jsonl').read_text()=='frozen test\n'
    assert json.loads((tmp_path/'audit.json').read_text())['train_sha256']==config['expected_training_sha256']
    with pytest.raises(ValueError,match='pool fingerprint'):
        apply(tmp_path,config)
