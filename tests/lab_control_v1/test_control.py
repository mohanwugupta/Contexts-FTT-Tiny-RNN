import json
import pytest
from experiments.cloud_open_research_v1.control import Spec,health


def test_spec_rejects_incomplete_or_expanding_pilot():
 with pytest.raises((ValueError,TypeError)):Spec.parse({})
 value=dict(root='/tmp/new-lab',runtime='/tmp/RUNTIME.json',runtime_sha256='a'*64,resources_run='/tmp/control',authorization='/tmp/auth.json',authorization_sha256='b'*64,preflight='/tmp/quota.json',preflight_sha256='c'*64,backup_repository='/tmp/backup',backup_branch='archive',cpu_ceiling=23000,window_seconds=1800,weekly_ceiling=85,expected_CPU_holds={'inherited_unknown_preflight_CPU':320})
 assert Spec.parse(value).window_seconds==1800
 with pytest.raises(ValueError):Spec.parse(dict(value,window_seconds=1801))
 assert Spec.parse(dict(value,weekly_ceiling=90)).weekly_ceiling==90
 with pytest.raises(ValueError):Spec.parse(dict(value,weekly_ceiling=91))
 with pytest.raises((ValueError,TypeError)):Spec.parse(dict(value,resume=True))


def test_monitor_deduplicates_and_recovers_without_touching_run(tmp_path):
 root=tmp_path/'run';root.mkdir();(root/'sentinel').write_text('unchanged')
 s=dict(root=str(root),at=200,controller_expected=True,companion_expected=False,controller=dict(verified=False),companion={},state=dict(status='running',heartbeat=199),unknown_calls=[],pending_CPU=[],active_jobs=[],finished=None,drained=False,backup=None)
 assert health(root,tmp_path/'monitor',snapshot=s)['events'][0]['kind']=='controller_unavailable'
 assert health(root,tmp_path/'monitor',snapshot=s)['events']==[]
 s['controller']={'verified':True};s['at']=201
 assert health(root,tmp_path/'monitor',snapshot=s)['events'][0]['kind']=='recovered'
 assert (root/'sentinel').read_text()=='unchanged'
 with pytest.raises(ValueError):health(root,root/'bad-state',snapshot=s)


def test_unknown_blocks_completion_and_active_reservation_is_not_unknown(tmp_path):
 root=tmp_path/'run';root.mkdir()
 s=dict(root=str(root),at=1,controller_expected=False,companion_expected=False,controller={},companion={},state=dict(status='completed'),unknown_calls=[dict(id='call',status='unknown')],pending_CPU=[dict(id='active',status='reserved')],active_jobs=[],finished={},drained=True,backup=None)
 kinds=[x['kind'] for x in health(root,tmp_path/'monitor',snapshot=s)['events']]
 assert 'unknown_usage' in kinds and 'completed' not in kinds


@pytest.mark.parametrize('ceiling',[85,90])
def test_preparation_creates_empty_history_with_one_pinned_runtime(tmp_path,monkeypatch,ceiling):
 from experiments.cloud_open_research_v1 import control,engine,records
 from research_search.orchestration.store import Store
 from research_search.common import write,sha
 from experiments.cloud_development_search_v1.controller import LIMITS
 source=tmp_path/'runtime/source';source.mkdir(parents=True);(source/'stub.py').write_text('# fixture')
 runtime=source.parent/'RUNTIME.json';write(runtime,dict(version='linux-role-runtime-v1',directory=str(source.parent),source=str(source),source_hashes={'stub.py':sha(source/'stub.py')},synthetic=True,image='sha256:'+'a'*64,socket='/var/run/docker.sock'))
 allowance=dict(spent=134,last_percent=82,reset=2000000000)
 resources=tmp_path/'quota-control';s=Store(resources/'data',LIMITS);engine.install(s);s.set('weekly_allowance',allowance);s.reserve_cpu('prior',3);s.reconcile_cpu('prior',3);s.reserve_cpu('inherited_unknown_preflight_CPU',320);s.close()
 auth=tmp_path/'AUTHORIZATION.json';records.seal(auth,dict(instruction=f'Owner requests fresh catalogue pilot, {ceiling}/{ceiling-2} limits, unchanged CPU ceiling',weekly_ceiling=ceiling,dispatch_stop=ceiling-2,window_seconds=1800,cpu_ceiling=1000))
 q=tmp_path/'PREFLIGHT.json';write(q,dict(isolation_passed=True,resources_removed=True,model_calls=0,weekly_percent=82,allowance=allowance,CPU_accounting={'cpu_seconds':3}))
 spec=tmp_path/'spec.json';root=tmp_path/'fresh'
 write(spec,dict(root=str(root),runtime=str(runtime),runtime_sha256=sha(runtime),resources_run=str(resources),authorization=str(auth),authorization_sha256=sha(auth),preflight=str(q),preflight_sha256=sha(q),backup_repository=str(tmp_path/'backup'),backup_branch='archive',cpu_ceiling=1000,window_seconds=1800,weekly_ceiling=ceiling,expected_CPU_holds={'inherited_unknown_preflight_CPU':320}))
 monkeypatch.setattr(control,'source_identity',lambda:dict(checkout=str(control.PROJECT),commit='fixture'))
 assert control.prepare(spec)['model_calls']==0
 assert control.validate(root)['valid']
 d=json.loads((root/'definition.json').read_text());assert d['limits']['cpu_seconds']==1000
 import sqlite3
 with sqlite3.connect((root/'data/campaign.sqlite').as_uri()+'?mode=ro',uri=True) as db:
  assert db.execute('select count(*) from calls').fetchone()[0]==0
  assert db.execute('select count(*) from open_programs').fetchone()[0]==0
 # A pin change is caught before launch. No process is started.
 (source/'stub.py').write_text('changed')
 with pytest.raises(ValueError):control.validate(root)


def test_runtime_definition_and_snapshot_are_both_pinned(tmp_path):
 from experiments.cloud_role_runner_v1.runtime import load_pinned
 from research_search.common import write,sha
 source=tmp_path/'source';source.mkdir();(source/'stub.py').write_text('original')
 r=tmp_path/'RUNTIME.json';write(r,dict(version='linux-role-runtime-v1',directory=str(tmp_path),source=str(source),source_hashes={'stub.py':sha(source/'stub.py')},image='sha256:'+'a'*64,socket='/var/run/docker.sock',synthetic=True))
 identity=sha(r);assert load_pinned(r,identity)['synthetic']
 (source/'extra.py').write_text('unreviewed')
 with pytest.raises(ValueError):load_pinned(r,identity)
 (source/'extra.py').unlink();d=json.loads(r.read_text());d['directory']='/different';r.write_text(json.dumps(d))
 with pytest.raises(ValueError):load_pinned(r,identity)


def test_health_current_uses_one_pointer_without_scientific_writes(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import control
 root=tmp_path/'run';root.mkdir();p=tmp_path/'CURRENT.json';p.write_text(json.dumps({'root':str(root),'weekly_ceiling':85}))
 monkeypatch.setattr('experiments.cloud_open_research_v1.status.project',lambda root:dict(root=str(root),at=1,state={},controller={},companion={},unknown_calls=[],pending_CPU=[],active_jobs=[],drained=False))
 r=control.health_current(p,tmp_path/'watch');assert r['scientific_read_only'] and not list(root.iterdir())
 assert len(list((tmp_path/'watch').glob('*/health.json')))==1


def test_launch_advances_pointer_only_after_both_services_and_backup(tmp_path,monkeypatch):
 from experiments.cloud_open_research_v1 import control
 from research_search.common import write
 root=tmp_path/'run';root.mkdir();pointer=tmp_path/'CURRENT.json';write(pointer,{'root':'/old-stopped'})
 spec=dict(root=str(root),runtime='/tmp/RUNTIME.json',runtime_sha256='a'*64,resources_run='/tmp/control',authorization='/tmp/auth.json',authorization_sha256='b'*64,preflight='/tmp/q.json',preflight_sha256='c'*64,backup_repository='/tmp/backup',backup_branch='archive',cpu_ceiling=1000,window_seconds=1800,weekly_ceiling=85,expected_CPU_holds={},current_pointer=str(pointer))
 write(root/'CONTROL_SPEC.json',{'spec':spec});write(root/'definition.json',{'runtime':spec['runtime']})
 monkeypatch.setattr(control,'validate',lambda root:dict(source={'commit':'fixture'}))
 monkeypatch.setattr('experiments.cloud_role_runner_v1.runtime.load_pinned',lambda *a:dict(synthetic=False))
 processes=[]
 class Process:
  def __init__(self,*a,**k):
   self.pid=100+len(processes);processes.append(self)
   assert json.loads(pointer.read_text())['root']=='/old-stopped'
   write(root/'START.json',{'started_at':10,'deadline':1810});write(root/'HEARTBEAT.json',{})
  def poll(self):return None
 monkeypatch.setattr(control.subprocess,'Popen',Process)
 monkeypatch.setattr('experiments.cloud_open_research_v1.status.project',lambda root:dict(controller={'verified':True},companion={'verified':len(processes)==2},backup={'remote_push_succeeded':True},state={'status':'running'}))
 assert control.launch(root)['verified'] and len(processes)==2
 assert json.loads(pointer.read_text())['root']==str(root)
 assert list((tmp_path/'pointer-history').iterdir())
 with pytest.raises(ValueError):control.launch(root)
 assert len(processes)==2


def test_explicit_empty_inherited_holds_do_not_restore_legacy_defaults(tmp_path):
 from experiments.srn_scaffolding_ab_v1.launch import known_resources
 from experiments.cloud_open_research_v1 import engine
 from research_search.orchestration.store import Store
 from experiments.cloud_development_search_v1.controller import LIMITS
 s=Store(tmp_path/'data',LIMITS);engine.install(s);s.set('weekly_allowance',{'spent':134,'last_percent':82,'reset':2000000000});s.close()
 assert known_resources(tmp_path,{})['holds']==[]
 with pytest.raises(ValueError):known_resources(tmp_path)
