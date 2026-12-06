import json
from pathlib import Path
from experiments.lab_tools_v1.efficiency import report


def fixture(root):
    (root/'replies').mkdir()
    (root/'replies/round-0001-open_review_owner_x_t1.json').write_text(json.dumps({'reply':{'status':'concluded','verdict':'supported','commands':[]},'usage':{'input_tokens':100,'output_tokens':10,'cached_input_tokens':50}}))


def test_self_reported_success_is_not_scientific_yield(tmp_path):
    fixture(tmp_path)
    value=report(tmp_path)
    assert value['scientific_efficiency']['reviewed_progress_units'] is None
    assert value['scientific_efficiency']['units_per_million_reported_tokens'] is None
    assert value['resources']['analysis']['reported_tokens']==110
    assert value['resources']['analysis']['cached_input_tokens']==50


def test_missing_usage_stays_unknown(tmp_path):
    fixture(tmp_path)
    (tmp_path/'replies/round-0001-open_pi.json').write_text(json.dumps({'reply':{}}))
    value=report(tmp_path)
    assert value['resources']['all']['missing_usage_replies']==1
    assert value['resources']['all']['complete'] is False


def reviewed_fixture(root):
    import sqlite3
    from experiments.cloud_open_research_v1 import records
    from experiments.lab_tools_v1.efficiency import hashed
    fixture(root)
    pi=root/'replies/round-0001-open_pi.json'
    pi.write_text(json.dumps({'reply':{'reason':'Reject this mechanism on saved evidence'},'usage':{'input_tokens':50,'output_tokens':10,'cached_input_tokens':0}}))
    q=root/'research_records/analysis_owner_v1/q/state.json'
    records.seal(q,{'id':'q','turn':1,'status':'concluded','verdict':'unresolved'})
    (q.parent/'CURRENT.json').write_text(json.dumps({'source':str(q.relative_to(root)),'sha256':hashed(q)}))
    (root/'data').mkdir()
    with sqlite3.connect(root/'data/campaign.sqlite') as db:
        db.execute('create table calls(id text,status text,total integer,cached integer,raw text)')
        for cid,path in [('analysis',root/'replies/round-0001-open_review_owner_x_t1.json'),('pi',pi)]:
            saved=json.loads(path.read_text());saved['call_id']=cid;path.write_text(json.dumps(saved));u=saved['usage']
            db.execute('insert into calls values (?,?,?,?,?)',(cid,'reconciled',u['input_tokens']+u['output_tokens'],u.get('cached_input_tokens',0),json.dumps(u)))
    ref={'path':str(pi.relative_to(root)),'sha256':hashed(pi)}
    review={'version':'analysis-efficiency-v1','run':str(root),'entries':[{'question_id':'q','decision_key':'mechanism-choice','outcome':'decision_resolved','reviewer':'audit reviewer','rationale':'The PI used an evidence-based negative result to reject the mechanism','evidence':[ref],'decision_reply':ref}]}
    path=root/'review.json';path.write_text(json.dumps(review));return path,review


def test_negative_result_can_have_reviewed_decision_value(tmp_path):
    path,_=reviewed_fixture(tmp_path)
    value=report(tmp_path,path)
    assert value['scientific_efficiency']['reviewed_progress_units']==1
    assert value['scientific_efficiency']['reported_tokens_per_unit']==170
    assert value['scientific_efficiency']['review_coverage']==1


def test_duplicate_decisions_are_not_extra_progress(tmp_path):
    import pytest
    path,review=reviewed_fixture(tmp_path)
    review['entries']*=2;path.write_text(json.dumps(review))
    with pytest.raises(ValueError,match='duplicate'):report(tmp_path,path)


def test_changed_evidence_invalidates_review(tmp_path):
    import pytest
    path,_=reviewed_fixture(tmp_path)
    (tmp_path/'replies/round-0001-open_pi.json').write_text('{}')
    with pytest.raises(ValueError,match='hash changed'):report(tmp_path,path)


def test_unreconciled_call_prevents_cost_rate(tmp_path):
    import sqlite3
    path,_=reviewed_fixture(tmp_path)
    with sqlite3.connect(tmp_path/'data/campaign.sqlite') as db:db.execute("insert into calls (id,status) values ('pending','reserved')")
    value=report(tmp_path,path)
    assert value['scientific_efficiency']['reviewed_progress_units']==1
    assert value['scientific_efficiency']['units_per_million_reported_tokens'] is None


def test_cli_exports_report_outside_run(tmp_path,capsys):
    from experiments.lab_tools_v1.cli import main
    root=tmp_path/'run';root.mkdir();fixture(root)
    before=(root/'replies/round-0001-open_review_owner_x_t1.json').read_bytes()
    assert main(['efficiency','--run',str(root),'--out',str(tmp_path/'out')])==0
    assert (tmp_path/'out/efficiency.json').exists()
    assert (root/'replies/round-0001-open_review_owner_x_t1.json').read_bytes()==before
