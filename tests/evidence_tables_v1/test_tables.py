import json
from pathlib import Path
import pytest
from research_search.common import write,sha


def fixture(root,n=72):
 jid='open-fixture';folder=root/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
 reports=[];manifest=[]
 for i in range(n):
  config=dict(seed=i%2,starting_context='A' if i%2==0 else 'B',context_scale=1.,context_mode='recurrent',learning_rate=.1,blocks=3)
  segments=[dict(start_step=j,end_step=j+1,active_context='A',active_loss_gain=.2,inactive_loss_gain=-.1 if i==n-1 else .1,before_losses={'A':1.,'B':1.},after_losses={'A':.8,'B':1.1 if i==n-1 else .9}) for j in range(3)]
  reports.append(dict(trial_id='trial_'+str(i),report=dict(config=config,initial_losses={'A':1.,'B':1.},final_losses={'A':.4,'B':1.3 if i==n-1 else .7},segments=segments,completed_training=True)))
  manifest.append(dict(trial_id='trial_'+str(i),config=config,status='completed',schedule='alternating'))
 manifest.append(dict(trial_id='failed-explicit',config={'seed':99},status='failed'))
 write(folder/'all_reports.json',reports);write(folder/'manifest.json',manifest)
 write(folder.parent/'ARTIFACTS.json',{p.name:sha(p) for p in folder.iterdir()});return jid,folder


def test_complete_sweep_preserves_last_trial_failed_rows_and_negative_gains(tmp_path):
 from experiments.cloud_open_research_v1.evidence_tables import build
 jid,folder=fixture(tmp_path);result=build(tmp_path,jid,program='p')
 assert len(result['tables']['trials'])==73
 row=next(x for x in result['tables']['trials'] if x['trial_id']=='trial_71')
 assert row['final_B']==1.3 and row['inactive_gain_mean']==pytest.approx(-.1)
 assert next(x for x in result['tables']['trials'] if x['trial_id']=='failed-explicit')['final_A'] is None
 assert {x['phase'] for x in result['tables']['blocks']}=={'early','middle','late'}
 assert all(x['source']['sha256'] for x in result['tables']['trials'])


def test_queries_filter_group_and_page_without_executing_code(tmp_path):
 from experiments.cloud_open_research_v1.evidence_tables import build,query
 jid,_=fixture(tmp_path);data=build(tmp_path,jid)
 r=query(data,dict(table='trials',where=[dict(field='status',op='eq',value='completed')],group_by=['seed'],aggregates=[dict(field='final_A',op='mean',as_name='mean_A')]))
 assert r['complete'] and len(r['rows'])==2 and all(x['mean_A']==pytest.approx(.4) for x in r['rows'])
 page=query(data,dict(table='trials',columns=['trial_id','final_B'],limit=2,offset=70))
 assert page['total_rows']==73 and not page['complete'] and len(page['rows'])==2
 for bad in [dict(table='trials',python='open("/etc/passwd")'),dict(table='trials',where=[dict(field='status',op='eval',value='x')]),dict(table='../auth.json')]:
  with pytest.raises(ValueError):query(data,bad)


def test_mutated_artifact_and_unsafe_job_are_rejected(tmp_path):
 from experiments.cloud_open_research_v1.evidence_tables import build
 jid,folder=fixture(tmp_path,2);(folder/'all_reports.json').write_text('[]')
 with pytest.raises(ValueError,match='hash'):build(tmp_path,jid)
 with pytest.raises(ValueError):build(tmp_path,'../../auth.json')


def test_native_query_returns_computed_numbers_without_calling_reviewer(tmp_path):
 from experiments.cloud_open_research_v1 import evidence
 jid,_=fixture(tmp_path,2)
 class NeverDB:
  def execute(self,*a,**k):raise AssertionError('Native query needs no ledger mutation')
 class Store:db=NeverDB()
 result=evidence.analyze(tmp_path,Store(),dict(action='analyze',program='p',parent=jid,request={'table_query':{'table':'trials','columns':['trial_id','final_A']}}),1,0,lambda *a:pytest.fail('No model reviewer'),[])
 assert result['model_calls']==0 and result['table_result']['returned_rows']==3


def test_cache_exports_are_immutable_and_csv_is_present(tmp_path):
 from experiments.cloud_open_research_v1.evidence_tables import build,save
 jid,_=fixture(tmp_path,2);d=build(tmp_path,jid);p=save(tmp_path,d);old=sha(p)
 assert save(tmp_path,d)==p and sha(p)==old
 assert (p.parent/'trials.csv').read_text().count('trial_1')==1


def test_compact_history_keeps_computed_values_and_marks_coverage():
 from experiments.cloud_open_research_v1.manager import compact_history
 result=dict(action='analyze',model_calls=0,review={},table_result=dict(table='trials',rows=[{'trial_id':'last','final_A':.7}],total_rows=1,offset=0,complete=True,source_identity='fixture'))
 item=compact_history([dict(round=1,results=[result])])['recent_rounds'][0]['results'][0]
 assert item['table_result']['rows']==[['last',.7]] and item['table_result']['complete']
 assert item['model_calls']==0
