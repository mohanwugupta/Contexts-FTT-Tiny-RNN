import math
import pytest
from experiments.lab_tools_v1.saved_analysis import compare_values, summarize_assays, summarize_behavior, locate_values


def test_compare_detects_late_mismatch_and_nan():
    a=list(range(1000));b=a.copy();b[-1]+=0.25
    r=compare_values(a,b)
    assert not r['equal'] and r['numeric_pairs']==1000
    assert r['max_abs_difference']==.25 and r['first_mismatch']['path']==[999]
    assert not compare_values(float('nan'),float('nan'))['equal']


def test_shape_mismatch_not_equal():
    assert not compare_values([[1,2]],[[1],[2]])['equal']


def test_locator_returns_measurement_paths_not_pointer_contents():
    r=locate_values({'records':[{'update_assay':{'gain':-1}}],'source':'private/secret'},'update_assay')
    assert r[0]['path']==['records',0,'update_assay']
    assert len(r)==1


def test_assays_preserve_negative_gains_and_missing_branches():
    data=[{'trial_id':'t','block':1,'update_assay':{'status':'available','branches':{'raw_A':{'update_context':'A','signed_ce_gains':{'A':-.2,'B':.1},'actual_displacement_norm':.02}}}}]
    r=summarize_assays(data)
    assert r['rows'][0]['active_minus_other_gain']==pytest.approx(-.3)
    assert r['rows'][0]['ce_recomputed'] is False
    assert r['coverage']['assay_objects']==1
    assert r['rows'][0]['missing_expected_branches']


def test_absolute_before_mean_and_incomplete_block():
    trial={'trial_id':'t','seed':0,'condition':'alternating_A','initial_parameter_sha256':'i','schedule_complete':False,'errors':[], 'probe_errors':[], 'analyzed_sequences':[{'block':1,'sequence':2,'context':'A','loss':1}], 'boundaries':[{'block':2,'absolute':.2,'signed':.2},{'block':3,'absolute':.2,'signed':-.2}], 'block_learning':[]}
    r=summarize_behavior([trial],{'t':{'config_id':'c'}})['trials'][0]
    assert r['phases'][0]['mean_absolute_boundary']==pytest.approx(.2)
    assert r['phases'][0]['mean_signed_boundary']==0
    assert r['blocks'][0]['mean_CE'] is None


def fixture(root):
    import runpy
    from pathlib import Path
    return runpy.run_path(str(Path(__file__).parents[1]/'lab_tools_v1/test_tools.py'))['fixture'](root)


def publish(root,name,value):
    import json
    from research_search.common import sha
    folder=root/'open_attempts/job/artifacts'
    (folder/name).write_text(json.dumps(value))
    manifest=folder.parent/'ARTIFACTS.json';m=json.loads(manifest.read_text());m[name]=sha(folder/name);manifest.write_text(json.dumps(m))


def duplicate_job(root,jid='other'):
    import sqlite3,shutil
    shutil.copytree(root/'open_attempts/job',root/'open_attempts'/jid)
    with sqlite3.connect(root/'data/campaign.sqlite') as db:
        db.execute('insert into open_jobs select ?,program,mode,parent,status,?,request,result from open_jobs where id=?',(jid,jid+'-cpu','job'))


def test_full_tool_chain_and_ledger_unchanged(tmp_path):
    import json
    from research_search.common import sha
    from experiments.lab_tools_v1.saved_analysis import execute
    root=fixture(tmp_path/'run');before=sha(root/'data/campaign.sqlite')
    d=execute(root,'behavior-summary',{'job_id':'job'})
    assert len(d['trials'])==5
    assert d['trials'][0]['phases'][0]['mean_absolute_boundary']==pytest.approx(.01)
    assert d['trials'][0]['blocks'][0]['mean_CE'] is not None
    publish(root,'diagnostics.json',[{'trial_id':'t','block':1,'update_assay':{'status':'unavailable','reason':'not measured'}}])
    located=execute(root,'evidence-locate',{'job_id':'job','field':'update_assay'})
    assert located['coverage']['matches']==1
    assay=execute(root,'assay-summary',{'job_id':'job'})
    assert assay['coverage']['assay_objects']==1 and assay['unavailable']
    assert sha(root/'data/campaign.sqlite')==before


def test_saved_compare_missing_trial_duplicate_and_changed_probability(tmp_path):
    import json
    from experiments.lab_tools_v1.saved_analysis import saved_compare
    root=fixture(tmp_path/'run');duplicate_job(root)
    folder=root/'open_attempts/other/artifacts';path=folder/'human_sequence_trace.json'
    data=json.loads(path.read_text());data['trials'].pop()
    from research_search.common import sha
    def save():
        path.write_text(json.dumps(data));manifest=folder.parent/'ARTIFACTS.json';m=json.loads(manifest.read_text());m[path.name]=sha(path);manifest.write_text(json.dumps(m))
    save();r=saved_compare(root,'job','other');assert r['coverage']['unmatched_left'] and r['primary_probabilities_equal'] is None
    data['trials'].append(data['trials'][0]);save();r=saved_compare(root,'job','other');assert r['coverage']['ambiguous_keys']
    data['trials'].pop();data['trials'][0]['sequences'][-1]['probabilities'][0][0]+=.01;save()
    r=saved_compare(root,'job','other');assert any(not row['equal'] for t in r['rows'] for row in t['checks']['sequences']['rows'])


def test_tampered_artifact_rejected(tmp_path):
    from experiments.lab_tools_v1.saved_analysis import behavior_summary
    root=fixture(tmp_path/'run');(root/'open_attempts/job/artifacts/human_sequence_trace.json').write_text('{}')
    with pytest.raises(ValueError,match='changed|hash mismatch'):behavior_summary(root,'job')


def test_analyst_command_export_and_retained_result(tmp_path):
    from experiments.cloud_open_research_v1.analysis_owner import execute_command
    from experiments.cloud_open_research_v1 import records
    import json
    root=fixture(tmp_path/'run')
    state={'id':'question','evidence':[]}
    result=execute_command(root,state,{'kind':'behavior-summary','payload_json':json.dumps({'job_id':'job'})},0)
    full=records.unseal(root/result['retained_source'])
    assert len(full['trials'])==5 and full['coverage']['complete_schedules']==5
    assert result['source_identity']
    from experiments.cloud_open_research_v1.prompt_transport import load_page
    page=load_page(root,{'source':result['retained_source'],'sha256':result['retained_sha256'],'json_path':['coverage'],'offset':0})
    assert page['complete']


def test_cli_exports_full_json(tmp_path,capsys):
    from experiments.lab_tools_v1.cli import main
    import json
    root=fixture(tmp_path/'run')
    assert main(['behavior-summary','--run',str(root),'--job','job','--out',str(tmp_path/'out')])==0
    assert len(json.loads((tmp_path/'out/behavior-summary.json').read_text())['trials'])==5


def test_safe_checkpoint_tensor_comparison_detects_parameter_change(tmp_path):
    import torch,json
    from research_search.common import sha
    from experiments.lab_tools_v1.saved_analysis import checkpoint_compare
    root=fixture(tmp_path/'run');duplicate_job(root)
    for jid,value in [('job',1.),('other',1.25)]:
        folder=root/'open_attempts'/jid/'artifacts';torch.save({'state_dict':{'w':torch.tensor([value])}},folder/'final.pt')
        manifest=folder.parent/'ARTIFACTS.json';m=json.loads(manifest.read_text());m['final.pt']=sha(folder/'final.pt');manifest.write_text(json.dumps(m))
    r=checkpoint_compare(root,'job','other',{'checkpoint':'final.pt'},{'checkpoint':'final.pt'})
    assert r['available'] and not r['comparison']['equal']
    assert r['comparison']['max_abs_difference']==.25


def test_identical_incomplete_traces_never_certify_equality(tmp_path):
    from experiments.lab_tools_v1.saved_analysis import saved_compare
    root=fixture(tmp_path/'run');duplicate_job(root)
    # Fixture lacks probes: comparing two equally incomplete artifacts is unknown.
    r=saved_compare(root,'job','other')
    assert r['primary_probabilities_equal'] is None
    assert not r['coverage']['complete']


def test_assay_recomputed_ce_uses_probabilities_and_norms():
    from experiments.srn_human_matched_v1.protocol import SEQUENCE
    def probabilities(p):return [[p if k==target else (1-p)/3 for k in range(4)] for target in SEQUENCE[1:]]
    branch={'update_context':'A','before_probabilities':{'A':probabilities(.5),'B':probabilities(.5)},'after_probabilities':{'A':probabilities(.25),'B':probabilities(.5)},'signed_ce_gains':{'A':999,'B':999},'named_actual_displacement_tensors':{'w':[3.,4.]}}
    row=summarize_assays([{'update_assay':{'branches':{'raw_A':branch}}}])['rows'][0]
    assert row['recomputed_signed_gains']['A']==pytest.approx(-math.log(2))
    assert row['active_minus_other_gain']==pytest.approx(-math.log(2))
    assert row['recomputed_actual_displacement_norm']==5
