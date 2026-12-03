import json,time
from pathlib import Path
from research_search.common import write,sha
from research_search.orchestration.store import Store
from experiments.cloud_development_search_v1 import controller as c
from experiments.cloud_open_research_v1 import engine,records
from experiments.srn_behavior_discovery_v2.runner import StrongPilot
from experiments.srn_behavior_discovery_v2.protocol import cases
SOURCE='def run(request, output_dir):\n return {}\ndef predict(request, checkpoint_dir):\n return {"probabilities": []}\n'


def test_second_coordinator_receives_first_loop_measurements_and_errors_stay_local(tmp_path,monkeypatch):
 p=StrongPilot.__new__(StrongPilot);p.root=tmp_path;p.study=tmp_path/'study';p.study.mkdir();p.limits=c.LIMITS;p.deadline=time.time()+300;p.history=[];p.definition={};p.auth={}
 p.store=Store(tmp_path/'accounting',c.LIMITS);p.store.control('running');p.science=Store(p.study/'data',c.LIMITS);engine.install(p.science);p.science.control('running');seen=[]
 monkeypatch.setattr(p,'fixture',lambda:None);monkeypatch.setattr(p,'guard',lambda:None)
 def ask(label,schema,task,context=None):
  seen.append(label)
  if label.startswith('author-'):reply=dict(id=label.replace('-','_'),hypothesis='h',alternative='a',source=SOURCE)
  elif label=='round-1-coordinator':
   reply=dict(plans=[dict(action='pilot',program='author_modeler',parent=None,cpu_seconds=10,wall_seconds=20,request_json='{"seed":201}',reason='test',outcomes='distinguish',research_log=dict(predictions=[dict(metric='A loss',effect='decrease',basis='hypothesis')]))],reason='test',stop=False,experiment_assessments=[])
  elif label=='round-2-coordinator':
   view=context['evidence_board'];assert len(view['experiments'])==1
   assert view['experiments'][0]['observations']['arms']['single']['final_losses']['A']==.5
   assert context['measurement_visibility']['unavailable_or_unparsed_measurements']==[]
   reply=dict(plans=[],reason='fixture complete',stop=False,experiment_assessments=[])
  else:reply=dict(assessment='fixture',uncertainties='fixture',next_test='fixture',experiment_assessments=[],recommended_program='',recommended_job='')
  write(tmp_path/'replies'/(label+'.json'),dict(reply=reply),True);return reply
 monkeypatch.setattr(p,'ask',ask)
 def work(plan,eid):
  local=Store(p.study/'data',c.LIMITS);program=json.loads(local.db.execute('select value from open_programs where id=?',(plan['program'],)).fetchone()[0]);jid=engine.job_identity(program,plan,'pilot');result=dict(job_id=jid,program=program['id'],passed=True,mode='pilot')
  folder=p.study/'open_attempts'/jid/'artifacts';folder.mkdir(parents=True)
  write(folder/'report.json',dict(initial_losses={'A':1.,'B':1.},final_losses={'A':.5,'B':.9}));write(folder.parent/'ARTIFACTS.json',{'report.json':sha(folder/'report.json')})
  local.db.execute('insert into open_jobs values(?,?,?,?,?,?,?,?)',(jid,program['id'],'pilot',None,'completed','cpu-fixture',json.dumps(plan),json.dumps(result)))
  records.finish_proposal(p.study,eid,result);local.close();return result
 monkeypatch.setattr(p,'work',work)
 p.run()
 assert seen.count('round-1-coordinator')==seen.count('round-2-coordinator')==1
 assert (tmp_path/'FINISHED.json').exists()
