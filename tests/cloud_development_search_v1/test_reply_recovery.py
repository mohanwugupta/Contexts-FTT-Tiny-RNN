import os,json,pytest,hashlib
from pathlib import Path
from experiments.cloud_development_search_v1.reply_recovery import recover_saved_outputs

def test_saved_outputs_recovered_without_calls_or_ledger_changes(tmp_path):
    source=os.environ.get('CLOUD48_RECOVERY_SOURCE')
    if not source:pytest.skip('Historical source not supplied')
    source=Path(source);before=hashlib.sha256((source/'data/campaign.sqlite').read_bytes()).hexdigest()
    result=recover_saved_outputs(source,tmp_path/'recovery')
    assert result['recovered_replies']==33 and result['unique_configurations']==7 and result['untested_configurations']==6
    assert result['historical_tokens']==1078252 and result['new_model_calls']==0
    assert hashlib.sha256((source/'data/campaign.sqlite').read_bytes()).hexdigest()==before
    for entry in result['records']:
        p=tmp_path/'recovery'/entry['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
        value=json.loads(p.read_text());assert value['scientific_status']=='proposal_only_no_new_experimental_result'

def test_archived_proposal_reuse_keeps_usage_and_validates_provenance(tmp_path):
    import shutil
    from experiments.cloud_development_search_v1.reply_recovery import reuse_archived_proposal
    from experiments.cloud_development_search_v1.controller import LIMITS
    from research_search.common import write,sha
    from research_search.orchestration.store import Store
    source=os.environ.get('CLOUD48_RECOVERY_SOURCE');recovered=os.environ.get('CLOUD48_RECOVERED_REPLIES')
    if not source or not recovered:pytest.skip('Recovery fixtures not supplied')
    source=Path(source);artifact=Path(recovered)/'round-45-delib_learning.json';record=json.loads(artifact.read_text())
    root=tmp_path/'run';(root/'data').mkdir(parents=True)
    shutil.copyfile(source/'data/campaign.sqlite',root/'data/campaign.sqlite')
    for relative in record['source_hashes']:
        p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/relative,p)
    path=root/'recovered/reply.json';path.parent.mkdir();shutil.copyfile(artifact,path)
    label='round-45-delib_learning-memory-v6';slot={'artifact':'recovered/reply.json','sha256':sha(path)}
    definition={'recovered_role_slots':{label:slot}}
    write(root/'MIGRATION.json',dict(owner_authorized=True,recovered_role_slots={label:slot},predecessor_hashes=record['source_hashes']))
    store=Store(root/'data',LIMITS)
    try:
        before=store.totals()
        assert reuse_archived_proposal(root,definition,store,label,'delib_learning')==record['reply']
        assert reuse_archived_proposal(root,definition,store,label,'delib_learning')==record['reply']
        assert store.totals()==before
        assert len((root/'events.jsonl').read_text().splitlines())==1
        path.write_text('{}')
        with pytest.raises(RuntimeError,match='artifact'):reuse_archived_proposal(root,definition,store,label,'delib_learning')
    finally:store.close()

def test_recovery_cursor_cannot_skip_numerical_results():
    from experiments.cloud_development_search_v1.reply_recovery import validate_scientific_cursor
    source=os.environ.get('CLOUD48_RECOVERY_SOURCE')
    if not source:pytest.skip('Historical source not supplied')
    source=Path(source)
    assert validate_scientific_cursor(source,45,{'resume_from_last_evaluated_round':44})
    with pytest.raises(ValueError):validate_scientific_cursor(source,44,{'resume_from_last_evaluated_round':43})
