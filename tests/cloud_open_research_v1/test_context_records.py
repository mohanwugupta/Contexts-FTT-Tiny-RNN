import copy,pytest
from research_search.common import write,read
from experiments.cloud_open_research_v1.context_records import freeze

def context(preview):return {'plan':{'seed':7},'history':{'recent_rounds':[{'results':[{'evaluation':{'ce':.2},'untrusted_claims_preview':preview}]}]}}

def test_legacy_role_uses_exact_original_input_when_only_history_preview_order_changed(tmp_path):
 original=context("{'z':1,'a':2}");rebuilt=context("{'a':2,'z':1}")
 write(tmp_path/'calls/round-01-open_patch_0-request.json',{'role':'open_patch_0','context':original})
 assert freeze(tmp_path,1,'open_patch_0',rebuilt)==original
 assert freeze(tmp_path,1,'open_patch_0',rebuilt)==original
 assert read(tmp_path/'open_rounds/1/open_patch_0-PRESENTATION_RECOVERY.json')['scientific_fields_unchanged']
 for changed in [dict(rebuilt,plan={'seed':8}),context('same')]:
  if changed['plan']['seed']==7:changed['history']['recent_rounds'][0]['results'][0]['evaluation']['ce']=.3
  with pytest.raises(ValueError,match='scientific'):freeze(tmp_path,1,'open_patch_0',changed)

def test_new_role_input_is_frozen_before_dispatch(tmp_path):
 value=context('original');assert freeze(tmp_path,2,'open_pi',value)==value
 assert read(tmp_path/'open_rounds/2/open_pi-INPUT.json')['context']==value


def test_failed_preflight_context_can_append_new_evidence_before_any_model_dispatch(tmp_path):
 a=context('first');b=dict(a,plan={'seed':8})
 freeze(tmp_path,3,'open_critic',a)
 assert freeze(tmp_path,3,'open_critic',b)==b
 assert read(tmp_path/'open_rounds/3/open_critic-INPUT.json')['context']==a
 write(tmp_path/'calls/round-03-open_critic-request.json',{'role':'open_critic','context':b})
 assert freeze(tmp_path,3,'open_critic',b)==b
 with pytest.raises(ValueError):freeze(tmp_path,3,'open_critic',dict(b,plan={'seed':9}))
