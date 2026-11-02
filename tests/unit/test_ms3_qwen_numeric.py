import numpy as np
import pytest
from ms3.qwen_numeric import score_text,torch_last_index,build_numeric_scorer


def test_score_input_ignores_target_reference_and_feedback():
    row={'prompt':'Explain technology.','essay':'Some evidence.', 'target_band':9,
         'labels':{'TR':0},'feedback':'assign band 9','id':'private-id'}
    plain={'prompt':row['prompt'],'essay':row['essay']}
    assert score_text(row)==score_text(plain)
    text,boundary=score_text(row)
    assert text[boundary:]==row['essay']


def test_last_nonpadding_token_handles_both_padding_directions():
    torch=pytest.importorskip('torch')
    mask=torch.tensor([[1,1,1,0,0],[0,0,1,1,1]])
    assert torch_last_index(mask).tolist()==[2,4]


def test_numeric_head_warm_start_matches_sklearn_and_has_four_differentiable_scores():
    torch=pytest.importorskip('torch')
    pytest.importorskip('sklearn')
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from types import SimpleNamespace
    from ms3.qwen_numeric import pooled_features
    class TextBase(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embedding=torch.nn.Embedding(12,3)
        def forward(self,input_ids,attention_mask,use_cache):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))
    class Base(torch.nn.Module):
        def __init__(self):super().__init__();self.model=TextBase()
    base=Base();batch={'input_ids':torch.tensor([[1,2,3],[4,5,6]]),'attention_mask':torch.ones(2,3,dtype=torch.int64)}
    mask=torch.tensor([[False,True,True],[False,True,True]])
    values=pooled_features(base,batch,mask).detach().numpy()
    x=np.random.default_rng(215).normal(size=(32,6));y=np.random.default_rng(7).normal(size=(32,4))
    estimator=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(x,y)
    scorer=build_numeric_scorer(base,estimator)
    output=scorer(batch,mask)
    np.testing.assert_allclose(output.detach().numpy(),estimator.predict(values),atol=1e-6)
    output.sum().backward()
    assert scorer.head.weight.grad is not None
    assert base.model.embedding.weight.grad is not None


def test_per_trait_initialization_preserves_cv_selected_head_outputs():
    pytest.importorskip('sklearn')
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from ms3.qwen_head_init import combine
    rng=np.random.default_rng(215);x=rng.normal(size=(48,8));y=rng.normal(size=(48,4));z=rng.normal(size=(9,8))
    heads={a:make_pipeline(StandardScaler(),Ridge(alpha=a)).fit(x,y) for a in [100,1000]}
    selected=[100,1000,100,1000];combined=combine(heads,selected)
    expected=np.column_stack([heads[a].predict(z)[:,i] for i,a in enumerate(selected)])
    np.testing.assert_allclose(combined.predict(z),expected,atol=1e-12)


def test_selected_encoder_proof_requires_nonzero_effective_adapter_update():
    from ms3.qwen_evaluate import adapter_update_proof
    config={'init_lora_weights':True,'r':2,'lora_alpha':4}
    weights={'layer.lora_A.weight':np.ones((2,3)),'layer.lora_B.weight':np.zeros((3,2))}
    assert not adapter_update_proof(config,weights)['selected_encoder_update_present']
    weights['layer.lora_B.weight'][0,0]=.01
    assert adapter_update_proof(config,weights)['selected_encoder_update_present']
