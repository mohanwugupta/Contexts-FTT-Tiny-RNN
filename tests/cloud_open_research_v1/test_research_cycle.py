import json,sqlite3,time
from pathlib import Path
import pytest
from research_search.common import write,read,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import engine,records,productivity
from experiments.cloud_open_research_v1.fixture import SOURCE
from experiments.cloud_open_research_v1 import research_cycle as cycle


def fixture(tmp):
 s=Store(tmp/'data',c.LIMITS);engine.install(s);s.control('running')
 engine.register(s,dict(id='p',hypothesis='Private allocation explains specificity',alternative='Shared learning explains it',source=SOURCE))
 return s


def job(tmp,s,jid='job',status='completed',claims=None,parent=None):
 plan=dict(action='pilot',program='p',parent=parent,cpu_seconds=10,wall_seconds=20,request={'seed':7},reason='test',outcomes='inform decision')
 result=dict(passed=status=='completed',untrusted_claims=claims or {})
 s.db.execute('INSERT INTO open_jobs VALUES(?,?,?,?,?,?,?,?)',(jid,'p','pilot',parent,status,'cpu-'+jid,json.dumps(plan),json.dumps(result)))
 s.db.commit()
 return plan


def artifacts(tmp,jid,**files):
 folder=tmp/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
 for name,value in files.items():write(folder/name,value)
 write(folder.parent/'ARTIFACTS.json',{name:sha(folder/name) for name in files})
 return folder


def test_success_failed_and_rejected_proposals_keep_predictions_separate(tmp_path):
 s=fixture(tmp_path);plan=job(tmp_path,s,claims={'completed_optimizer_updates_this_run':16})
 plan['research_log']=dict(prior_observations=['observation1'],changes='change',rationale='why',predictions=[dict(metric='A loss',effect='decrease',basis='private update')],interpretation_criteria='if not then revise')
 eid=records.propose(tmp_path,s,plan,1,0);before=records.proposal_path(tmp_path,eid).read_bytes()
 records.finish_proposal(tmp_path,eid,{'status':'completed','job_id':'job'})
 records.propose(tmp_path,s,dict(plan,action='develop',program='rejected'),1,1)
 job(tmp_path,s,'bad',status='failed')
 board=cycle.build(tmp_path,s,[])
 assert len(board['experiments'])==2 and len(board['proposals'])==2
 assert board['proposals'][0]['predictions'][0]['metric']=='A loss'
 assert board['proposals'][0]['recorded_at']>0
 assert board['experiments'][0]['scientific_verdict']=='unassessed'
 assert board['repairs'][0]['job_id']=='bad' and not board['repairs'][0]['automatic_retry']
 assert before==records.proposal_path(tmp_path,eid).read_bytes();s.close()


def test_verified_artifact_arithmetic_not_endpoint_success_or_interpretation(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 artifacts(tmp_path,'job',**{'RETURN.json':{'completed_optimizer_updates_this_run':16},'report.json':{'arms':{'A_first':{'initial_parameter_sha256':'a'*64,'initial_losses':{'A':1.,'B':1.},'final_losses':{'A':.6,'B':.9},'segments':[{'active_loss_gain':.4,'inactive_loss_gain':.1}]}}}})
 board=cycle.build(tmp_path,s,[]);e=board['experiments'][0]
 assert e['kind']=='training' and e['observations']['arms']['A_first']['loss_gains']['A']==pytest.approx(.4)
 assert e['observations']['arms']['A_first']['segments'][0]['inactive_to_active_gain']==pytest.approx(.25)
 assert e['scientific_verdict']=='unassessed' and e['observations']['provenance']=='arithmetic over program-reported artifacts; not independent replication'
 s.close()


def test_tampered_or_escaped_artifact_is_not_used(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s);f=artifacts(tmp_path,'job',**{'RETURN.json':{'completed_optimizer_updates_this_run':4}})
 write(f/'RETURN.json',{'completed_optimizer_updates_this_run':999})
 board=cycle.build(tmp_path,s,[])
 assert board['experiments'][0]['kind']=='unknown'
 assert any('hash' in w for w in board['experiments'][0]['warnings']);s.close()


def test_switching_preserves_negative_direction_and_checks_inputs(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 def pair(direction,a,b,label=0):
  return dict(direction=direction,control='carried',switched={'destination':[dict(input={'cue':[1,0,0]},label=0,ce=a)]},repeat={'destination':[dict(input={'cue':[1,0,0]},label=label,ce=b)]})
 artifacts(tmp_path,'job',**{'longitudinal_switching.json':{'measurements':[dict(global_step=16,raw_pairs=[pair('A->B',.8,.5),pair('B->A',.2,.5),pair('A->B',99,0,label=1)])]}})
 v=cycle.build(tmp_path,s,[])['experiments'][0]['observations']['switching'][0]
 assert v['directions']['A->B']['mean_first_destination_ce_difference']==pytest.approx(.3)
 assert v['directions']['B->A']['mean_first_destination_ce_difference']==pytest.approx(-.3)
 assert v['excluded_unmatched_pairs']==1 and v['parameter_freeze']=='unverified';s.close()


def test_snapshot_is_immutable_and_compact_context_retains_old_evidence_index(tmp_path):
 s=fixture(tmp_path)
 for i in range(15):job(tmp_path,s,'job'+str(i))
 b=cycle.build(tmp_path,s,[]);p=cycle.save(tmp_path,b,1);before=p.read_bytes()
 assert cycle.context(b,max_experiments=3)['omitted_experiments']==12
 assert len(cycle.context(b,max_experiments=3)['experiment_index'])==15
 cycle.save(tmp_path,b,1)
 with pytest.raises(ValueError):cycle.save(tmp_path,dict(b,changed=True),1)
 assert before==p.read_bytes();s.close()


def test_reviews_are_linked_and_not_promoted_to_observations(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 h=[dict(round=1,results=[dict(action='analyze',program='p',evidence_id='review1',review={'assessment':'plausible','uncertainties':'switching unknown','next_test':'frozen comparison'})])]
 b=cycle.build(tmp_path,s,h)
 assert b['interpretations'][0]['status']=='model interpretation'
 assert b['interpretations'][0]['next_test']=='frozen comparison'
 assert 'plausible' not in json.dumps(b['experiments'][0]['observations']);s.close()


def test_stage_and_missing_design_are_advisory(tmp_path):
 s=fixture(tmp_path);plan=job(tmp_path,s);plan['request']['research_design']={'stage':'confirmation','alternatives':[{'explanation':'carry','prediction':'reset removes gap'}],'advance_rationale':'pilot passed'}
 records.propose(tmp_path,s,plan,1,0)
 b=cycle.build(tmp_path,s,[]);v=b['proposals'][0]
 assert v['design']['stage']=='confirmation'
 assert b['confirmation_authorized'] is False and v['advisories'];s.close()


def test_efficiency_recognizes_actual_reported_update_field(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s,claims={'completed_optimizer_updates_this_run':16})
 job(tmp_path,s,'diag',claims={'completed_optimizer_updates_this_run':0})
 v=productivity.metrics(s,[])
 assert v['completed_by_kind']['training']==1 and v['completed_by_kind']['diagnostic']==1;s.close()


def test_conflicting_update_claims_do_not_classify_as_training(tmp_path):
 assert cycle.reported_updates({'optimizer_updates':1,'completed_optimizer_updates_this_run':0})['kind']=='unknown'
 assert cycle.reported_updates({'completed_optimizer_updates_this_run':True})['kind']=='unknown'
 assert cycle.reported_updates({'completed_optimizer_updates_this_run':-1})['kind']=='unknown'


def test_real_loop_supplies_board_and_seals_round_without_extra_roles(tmp_path):
 from tests.cloud_open_research_v1.test_open_manager import prepared
 from experiments.cloud_open_research_v1 import manager
 out,_=prepared(tmp_path);seen=[]
 def call(role,context,number):
  seen.append(role)
  if role in ['open_pi','open_critic']:
   assert 'evidence_board' in context and 'research_cycle' in context
   if role=='open_pi':return dict(plans=[],reason='fixture done',stop=number==2,addressed_message_ids=[])
   return dict(assessment='fixture',next_test='none',uncertainties='fixture')
  return dict(id=role,hypothesis='h',alternative='a',source=SOURCE)
 manager.run(out,None,call=call,execute=lambda p:pytest.fail('No numerical execution'))
 assert (out/'research_cycle/rounds/000001.json').exists()
 assert len(seen)==8


def test_assessment_references_are_retained_as_interpretations(tmp_path):
 s=fixture(tmp_path);plan=job(tmp_path,s);eid=records.propose(tmp_path,s,plan,1,0)
 records.assess(tmp_path,[dict(experiment_id=eid,comparison='predicted gain observed',interpretation='tentative',implications='replicate',verdict='partially_supported')],2,'open_pi')
 b=cycle.build(tmp_path,s,[])
 assert len(b['assessments'])==1 and b['assessments'][0]['value']['verdict']=='partially_supported'
 assert b['experiments'][0]['scientific_verdict']=='unassessed';s.close()


def test_followup_resolves_runtime_ticket_without_erasing_failure(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s,'failed',status='failed');plan=job(tmp_path,s,'fixed')
 plan['request']['research_design']={'repair_of':'failed','stage':'interface_check'}
 s.db.execute('update open_jobs set request=? where id=?',(json.dumps(plan),'fixed'));s.db.commit()
 b=cycle.build(tmp_path,s,[])
 assert b['repairs'][0]['resolution']=='followup_completed_runtime_only'
 assert b['experiments'][0]['status']=='failed' and len(b['experiments'])==2;s.close()


def test_symlink_artifact_does_not_escape_and_checkpoint_is_never_loaded(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s);f=artifacts(tmp_path,'job',**{'RETURN.json':{'completed_optimizer_updates_this_run':16}})
 (f/'RETURN.json').unlink();(f/'RETURN.json').symlink_to('/etc/passwd')
 (f/'checkpoint.pt').write_bytes(b'not a pickle')
 b=cycle.build(tmp_path,s,[])
 assert b['experiments'][0]['kind']=='unknown' and b['experiments'][0]['warnings'];s.close()


def test_snapshot_reuses_unchanged_cards_and_context_never_mutates_full_view(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 b=cycle.build(tmp_path,s,[]);before=json.dumps(b,sort_keys=True);cycle.save(tmp_path,b,1)
 files=list((tmp_path/'research_records/snapshots/research_cycle_experiments').glob('*.json'))
 cycle.context(b);cycle.save(tmp_path,b,2)
 assert list((tmp_path/'research_records/snapshots/research_cycle_experiments').glob('*.json'))==files
 assert json.dumps(b,sort_keys=True)==before;s.close()


def test_read_only_export_leaves_ledger_and_original_records_unchanged(tmp_path,monkeypatch,capsys):
 run=tmp_path/'run';s=fixture(run);job(run,s);s.set('open_history',[]);s.close()
 before=sha(run/'data/campaign.sqlite');dest=tmp_path/'export'
 monkeypatch.setattr('sys.argv',['research_cycle','--run',str(run),'--destination',str(dest)])
 cycle.main()
 assert sha(run/'data/campaign.sqlite')==before and not (run/'EVIDENCE_BOARD.json').exists()
 assert read(dest/'EVIDENCE_BOARD.json')['value']['experiments'][0]['job_id']=='job'


def test_prompt_carries_advisory_competing_predictions_and_scope():
 from experiments.cloud_open_research_v1.planning import build_prompt
 p=build_prompt('open_pi',{'research_cycle':{'version':cycle.VERSION}},[])
 assert 'decision_if_contradicted' in p and 'Missing fields are planning advice' in p
 assert 'Keep the owner scientific scope: linear activations' in p


def test_saved_host_loss_is_recomputed_and_wrong_claim_is_flagged(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 write(tmp_path/'EVALUATION.json',[{'input':{'context':'A'},'label':0}])
 artifacts(tmp_path,'prediction',**{'RETURN.json':{'probabilities':[[.5,.25,.125,.125]]}})
 write(tmp_path/'open_evaluations/job.json',dict(evaluation_job='prediction',evaluation_sha256=sha(tmp_path/'EVALUATION.json'),scores={'ce':999}))
 b=cycle.build(tmp_path,s,[]);exp=b['experiments'][0];score=exp['observations']['host_evaluation'][0]
 assert score['scores']['ce']==pytest.approx(.69314718056) and score['saved_ce_agrees'] is False
 assert exp['scientific_verdict']=='unassessed' and exp['warnings'];s.close()


def test_malformed_measurement_is_explicit_unknown_without_blocking_planning(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 artifacts(tmp_path,'job',**{'longitudinal_switching.json':{'measurements':[{'raw_pairs':[{'switched':None}]}]}})
 b=cycle.build(tmp_path,s,[])
 assert b['experiments'][0]['warnings'] and b['experiments'][0]['observations']['switching']==[];s.close()


def test_durable_backup_includes_board_index_and_deduplicated_cards(tmp_path):
 from experiments.cloud_open_research_v1.durable_backup import selected_files
 s=fixture(tmp_path);job(tmp_path,s);cycle.save(tmp_path,cycle.build(tmp_path,s,[]),1)
 files={str(p.relative_to(tmp_path)) for p in selected_files(tmp_path)}
 assert 'EVIDENCE_BOARD.json' in files and 'research_cycle/rounds/000001.json' in files
 assert any(p.startswith('research_records/snapshots/research_cycle_experiments/') for p in files);s.close()


def test_large_planning_text_cannot_evict_all_numerical_evidence(tmp_path):
 s=fixture(tmp_path)
 for i in range(4):
  jid='job'+str(i);plan=job(tmp_path,s,jid,claims={'completed_optimizer_updates_this_run':16})
  plan['request']['condition']='candidate'+str(i);plan['request']['seed']=101+i
  s.db.execute('update open_jobs set request=? where id=?',(json.dumps(plan),jid));s.db.commit()
  plan['research_log']={'predictions':[dict(metric='A loss',effect='gain '*3000,basis='mechanism '*3000)],'interpretation_criteria':'criteria '*3000}
  eid=records.propose(tmp_path,s,plan,1,i);records.finish_proposal(tmp_path,eid,{'status':'completed','text':'detail '*3000})
  artifacts(tmp_path,jid,**{'RETURN.json':{'completed_optimizer_updates_this_run':16},'report.json':{'seed':101+i,'initial_losses':{'A':1.,'B':1.},'final_losses':{'A':.6,'B':.9},'segments':[dict(active_context='A',active_loss_gain=.4,inactive_loss_gain=.1)]}})
 b=cycle.build(tmp_path,s,[]);v=cycle.context(b)
 assert len(v['experiments'])==4
 assert all(e['observations']['arms'] for e in v['experiments'])
 assert v['experiments'][0]['request_parameters']['seed']==101
 assert len(json.dumps(v,ensure_ascii=False).encode())<=24000;s.close()


def test_geometry_and_signed_training_boundary_measurements_survive_compaction(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s)
 artifacts(tmp_path,'job',**{'report.json':{'final_centroid_distance':.8,'published_mean_absolute_boundary_change':.2,'signed_boundary_events':[dict(direction='A->B',signed_boundary_change=-.2)]}})
 view=cycle.context(cycle.build(tmp_path,s,[]))['experiments'][0]['observations']
 assert view['reported_scalar_metrics']['final_centroid_distance']==.8
 assert view['training_boundary_changes']['A->B']['mean_signed_change']==-.2
 assert view['training_boundary_changes']['A->B']['frozen_switch_control'] is False;s.close()


def test_evaluation_only_rows_cannot_displace_training_measurements(tmp_path):
 s=fixture(tmp_path)
 for i in range(4):
  job(tmp_path,s,'train'+str(i));artifacts(tmp_path,'train'+str(i),**{'report.json':{'initial_losses':{'A':1.},'final_losses':{'A':.5}}})
 for i in range(4):
  job(tmp_path,s,'eval'+str(i));s.db.execute("update open_jobs set mode='evaluate' where id=?",('eval'+str(i),))
 s.db.commit();v=cycle.context(cycle.build(tmp_path,s,[]),max_experiments=4)
 assert all(e['mode']!='evaluate' and e['observations']['arms'] for e in v['experiments'])
 assert len(v['experiment_index'])==8;s.close()


def test_failed_job_keeps_error_visible_for_local_repair(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s,'bad',status='failed')
 s.db.execute('update open_jobs set result=? where id=?',(json.dumps({'untrusted_log_tails':{'STDERR.log':'RuntimeError: tensor shape mismatch'}}),'bad'));s.db.commit()
 view=cycle.context(cycle.build(tmp_path,s,[]))
 assert 'tensor shape mismatch' in str(view['experiments'][0]['execution_error']);s.close()


def test_excluded_evaluation_body_keeps_predict_failure_in_repair_context(tmp_path):
 s=fixture(tmp_path);job(tmp_path,s,'trained');job(tmp_path,s,'prediction',status='failed')
 s.db.execute("update open_jobs set mode='evaluate',result=? where id=?",(json.dumps({'untrusted_log_tails':{'STDERR.log':'KeyError: checkpoint configuration'}}),'prediction'));s.db.commit()
 v=cycle.context(cycle.build(tmp_path,s,[]))
 assert v['experiments'][0]['job_id']=='trained'
 assert 'checkpoint configuration' in str(v['repairs']);s.close()
