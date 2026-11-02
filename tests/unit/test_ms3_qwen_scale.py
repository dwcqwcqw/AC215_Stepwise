import json
import numpy as np
import pytest
from ms3.qwen_scale import original_cache
from ms3.qwen_numeric import MODEL,REVISION
from ms3.validation import records_digest


def fixture(tmp_path):
    data=tmp_path/'data';folder=tmp_path/'cache';data.mkdir();folder.mkdir()
    rows=[{'id':str(i),'prompt':'A real question','essay':'Different essay '+str(i),
           'family':str(i),'labels':dict.fromkeys(['TR','CC','LR','GRA'],6.)} for i in range(3)]
    audit={'splits':{}}
    for split,values in [('train-pilot',rows[:2]),('validation',rows[2:])]:
        (data/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in values))
        audit['splits'][split]={'records_sha256':records_digest(values)}
    (data/'audit.json').write_text(json.dumps(audit))
    receipt={'model':MODEL,'revision':REVISION,'precision':'float32',
        'training_records_sha256':records_digest(rows[:2]),'validation_records_sha256':records_digest(rows[2:])}
    (folder/'receipt.json').write_text(json.dumps(receipt))
    matrix=np.arange(3*2048,dtype=np.float32).reshape(3,2048);np.save(folder/'features.npy',matrix)
    return data,folder,rows,matrix


def test_reused_features_remain_bound_to_exact_row_identity(tmp_path):
    data,folder,rows,matrix=fixture(tmp_path);cached=original_cache(data,folder)
    assert cached['1'][0]==records_digest([rows[1]])
    np.testing.assert_array_equal(cached['1'][1],matrix[1])
    receipt=json.loads((folder/'receipt.json').read_text());receipt['training_records_sha256']='different-training'
    (folder/'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='records changed'):original_cache(data,folder)


def test_different_base_revision_or_nonfinite_features_cannot_enter_cache(tmp_path):
    data,folder,rows,matrix=fixture(tmp_path)
    receipt=json.loads((folder/'receipt.json').read_text());receipt['revision']='different-checkpoint'
    (folder/'receipt.json').write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='base/precision'):original_cache(data,folder)
    receipt['revision']=REVISION;(folder/'receipt.json').write_text(json.dumps(receipt))
    matrix[0,0]=np.nan;np.save(folder/'features.npy',matrix)
    with pytest.raises(ValueError,match='Incomplete'):original_cache(data,folder)
