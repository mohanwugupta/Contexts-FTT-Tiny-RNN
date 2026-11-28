import json,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
from experiments.cloud_role_runner_v1.contract import save,sha
import test_rehearsal as fixtures

class RecoveryTests(unittest.TestCase):
 runtime=fixtures.RehearsalTests.runtime
 evidence=fixtures.RehearsalTests.evidence
 def fixture(self,root):
  from experiments.cloud_role_runner_v1.rehearsal import prepare,open_store,request
  oldrt=self.runtime(root);oldrt.update(image='sha256:'+'a'*64,socket='/var/run/docker.sock',source=str(root/'source'),source_hashes={})
  (root/'source').mkdir();save(Path(oldrt['directory'])/'RUNTIME.json',oldrt)
  previous=root/'previous';prepare(previous,oldrt,self.evidence());s=open_store(previous);packet=request(s,oldrt)
  s.control('running');s.reserve_cpu('owner-specialist_initialization',120);s.reconcile_cpu('owner-specialist_initialization',2.84);s.set('phase','failed');s.control('stopped');started=s.get('started');s.close()
  a=previous/'attempts/specialist_initialization'
  save(a/'login/RECEIPT.json',dict(passed=False,mode='login',error_type='TimeoutError',reason='Call deadline/cancellation reached during setup; no model dispatched',resources_removed=True,relay_CPU_seconds=.063728948,wall_seconds=21.53536121797515))
  save(a/'login/DOCKER_COMMANDS.json',[dict(command=['docker','create','fake-agent'],returncode=0)])
  save(a/'TRANSPORT.json',dict(receipts=[],native_accounted_cpu=0))
  save(previous/'receipts/specialist_initialization.json',dict(passed=False,phase='failed',call_id=None,provider_usage=None,model_dispatch_attempted=False,started=started,deadline=started+21600))
  newrt=oldrt|dict(directory=str(root/'newrt'));save(Path(newrt['directory'])/'RUNTIME.json',newrt)
  return previous,oldrt,newrt,started,packet['approval_sha']
 def hashes(self,p):return {str(x.relative_to(p)):sha(x) for x in p.rglob('*') if x.is_file()}
 def test_prepare_preserves_source_and_clock_and_requires_new_approval(self):
  from experiments.cloud_role_runner_v1.recovery import prepare_recovery
  from experiments.cloud_role_runner_v1.rehearsal import open_store,call
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();old,oldrt,newrt,started,oldapproval=self.fixture(root);before=self.hashes(old)
   with patch('experiments.cloud_role_runner_v1.native.launch') as launch:r=prepare_recovery(old,root/'recovery',oldrt,newrt)
   launch.assert_not_called();self.assertEqual(before,self.hashes(old));self.assertEqual(r['started'],started);self.assertEqual(r['deadline'],started+21600);self.assertNotEqual(r['approval_sha'],oldapproval)
   s=open_store(root/'recovery')
   try:
    self.assertEqual(s.get('started'),started);self.assertEqual(s.totals()['tokens'],0);self.assertGreater(s.totals()['cpu_seconds'],2.84);self.assertEqual(s.totals()['reserved_cpu_seconds'],120)
    self.assertIsNotNone(s.db.execute("SELECT actual FROM cpu WHERE id='recovery-preparation' AND status='reconciled'").fetchone())
    with patch('experiments.cloud_role_runner_v1.native.launch') as again:
     with self.assertRaises(PermissionError):call(s,newrt,oldapproval)
    again.assert_not_called()
   finally:s.close()
 def test_expired_deadline_does_not_create_successor(self):
  from experiments.cloud_role_runner_v1.recovery import prepare_recovery
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();old,oldrt,newrt,started,_=self.fixture(root);before=self.hashes(old)
   with patch('experiments.cloud_role_runner_v1.recovery.time.time',return_value=started+21601):
    with self.assertRaisesRegex(ValueError,'deadline'):prepare_recovery(old,root/'recovery',oldrt,newrt)
   self.assertFalse((root/'recovery').exists());self.assertEqual(before,self.hashes(old))
 def test_new_approved_request_runs_once_without_reusing_predecessor_cpu_id(self):
  from experiments.cloud_role_runner_v1.recovery import prepare_recovery
  from experiments.cloud_role_runner_v1.rehearsal import open_store,call
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();old,oldrt,newrt,started,_=self.fixture(root);before=self.hashes(old)
   packet=prepare_recovery(old,root/'recovery',oldrt,newrt)
   reply=dict(id='initialization-proposal',hypothesis='Descriptive difference',prediction='Future check',alternative='Competing account')
   ev=[dict(type='turn.completed',usage=dict(input_tokens=100,output_tokens=20,cached_input_tokens=50)),dict(type='item.completed',item=dict(type='agent_message',text=json.dumps(reply)))]
   common=dict(passed=True,CPU_seconds=.1,relay_CPU_seconds=.1,wall_seconds=.1,returncode=0,stderr='')
   rr=[common|dict(mode='login',stdout='Logged in using ChatGPT'),common|dict(mode='quota',stdout='',process=dict(quota=dict(ordinary_usage_allowed=True,buckets={}))),common|dict(mode='exec',stdout='\n'.join(json.dumps(e) for e in ev))]
   auth=root/'synthetic-auth';auth.write_text('{"auth_mode":"chatgpt","tokens":{"access_token":"synthetic-token"}}')
   s=open_store(root/'recovery')
   try:
    with patch('experiments.cloud_role_runner_v1.native.launch',side_effect=rr) as launch:result=call(s,newrt,packet['approval_sha'],auth)
    self.assertTrue(result['passed'],result);self.assertEqual(launch.call_count,3);self.assertEqual(s.get('phase'),'specialist_learning')
    self.assertEqual(s.get('started'),started);self.assertEqual(s.totals()['tokens'],120);self.assertEqual(s.totals()['reserved_cpu_seconds'],120)
   finally:s.close()
   self.assertEqual(before,self.hashes(old))
 def test_changed_predecessor_blocks_opening_recovery_ledger(self):
  from experiments.cloud_role_runner_v1.recovery import prepare_recovery
  from experiments.cloud_role_runner_v1.rehearsal import open_store
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();old,oldrt,newrt,started,_=self.fixture(root);prepare_recovery(old,root/'recovery',oldrt,newrt)
   (old/'new-unreviewed-file').write_text('changed');db=root/'recovery/campaign.sqlite';before=sha(db)
   with self.assertRaisesRegex(ValueError,'Predecessor'):
    open_store(root/'recovery')
   self.assertEqual(sha(db),before)
 def test_call_record_uncertain_cleanup_or_process_blocks_recovery(self):
  from experiments.cloud_role_runner_v1.recovery import prepare_recovery
  for defect in ['call','update','cleanup','process','image']:
   with self.subTest(defect=defect),tempfile.TemporaryDirectory() as d:
    root=Path(d).resolve();old,oldrt,newrt,started,_=self.fixture(root)
    if defect in ['call','update']:
     import sqlite3
     db=sqlite3.connect(old/'campaign.sqlite')
     if defect=='call':db.execute("INSERT INTO calls VALUES('unknown','pilot_agent',19000,'unknown',NULL,NULL,NULL)")
     else:db.execute("INSERT INTO steps VALUES('job',1,'uncertain',NULL)")
     db.commit();db.close()
    elif defect=='cleanup':
     p=old/'attempts/specialist_initialization/login/RECEIPT.json';r=json.loads(p.read_text());r['resources_removed']=False;save(p,r)
    elif defect=='process':save(old/'attempts/specialist_initialization/login/stage/output/PROCESS.json',{'returncode':0})
    else:newrt['image']='sha256:'+'b'*64;save(Path(newrt['directory'])/'RUNTIME.json',newrt)
    before=self.hashes(old)
    with self.assertRaises(ValueError):prepare_recovery(old,root/'recovery',oldrt,newrt)
    self.assertFalse((root/'recovery').exists());self.assertEqual(before,self.hashes(old))
