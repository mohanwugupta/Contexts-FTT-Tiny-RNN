import hashlib,pytest
from experiments.cloud_open_research_v1.fixture import SOURCE

def reply(source=SOURCE):return dict(id='revision',hypothesis='h',alternative='a',base_source_sha256=hashlib.sha256(source.encode()).hexdigest(),edits=[dict(old='def run(request,output_dir):',new='def run(request,output_dir):')],audit='one bounded change',deferred_work=['new diagnostics'])

def test_patch_preserves_source_and_checks_exact_base():
 from experiments.cloud_open_research_v1.revisions import apply_revision
 base=dict(id='base',hypothesis='h',alternative='a',source=SOURCE)
 value=apply_revision(base,reply())
 assert value['source']==SOURCE and value['id']=='revision'
 bad=reply();bad['base_source_sha256']='a'*64
 with pytest.raises(ValueError,match='hash'):apply_revision(base,bad)

def test_patch_rejects_ambiguous_anchor_and_invalid_result_without_host_execution():
 from experiments.cloud_open_research_v1.revisions import apply_revision
 base=dict(id='base',hypothesis='h',alternative='a',source=SOURCE)
 value=reply();value['edits']=[dict(old=' ',new='x')]
 with pytest.raises(ValueError,match='unique'):apply_revision(base,value)
 value=reply();value['edits']=[dict(old='def run(request,output_dir):',new='def removed(request,output_dir):')]
 with pytest.raises(ValueError):apply_revision(base,value)
 assert base['source']==SOURCE
