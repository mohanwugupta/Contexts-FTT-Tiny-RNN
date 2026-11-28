import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from research_search.orchestration.store import Store
from research_search.common import sha,write
from experiments.cloud_development_search_v1.controller import LIMITS,role_schema


class RecoveryContracts(unittest.TestCase):
    def test_completed_role_uses_saved_receipt_without_transport(self):
        from experiments.cloud_development_search_v1.controller import call_role
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            store=Store(root/'data',LIMITS)
            store.control('running')
            label='round-01-coordinator_select'
            context={'known':'evidence'}
            schema=role_schema('coordinator_select')
            reply={'selected':'learning','reason':'saved result'}
            usage={'input_tokens':12000,'cached_input_tokens':0,'output_tokens':100}
            store.reserve_call('old-call','pilot_agent',19000,False)
            store.reconcile_call('old-call',usage)
            write(root/'calls'/(label+'-request.json'),dict(role='coordinator_select',schema=schema,context=context))
            write(root/'calls'/(label+'-exec')/'RECEIPT.json',dict(passed=True,resources_removed=True,isolation={'passed':True}))
            write(root/'replies'/(label+'.json'),reply)
            (root/'events.jsonl').write_text(json.dumps(dict(kind='role_completed',value=dict(label=label,call_id='old-call',usage=usage)))+'\n')
            try:
                with patch('experiments.cloud_development_search_v1.controller.launch',side_effect=AssertionError('No transport')):
                    self.assertEqual(call_role(root,{},store,{},root/'unused-auth',1,'coordinator_select',context,time.time()+100),reply)
                self.assertEqual(store.totals()['tokens'],12100)
            finally:store.close()

    def test_successful_model_reply_without_cleanup_proof_refused(self):
        from experiments.cloud_development_search_v1.controller import reuse_completed_role
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'calls/round-01-learning-exec').mkdir(parents=True)
            with self.assertRaises(RuntimeError):
                reuse_completed_role(root,None,'round-01-learning','learning',{})

    def test_recovery_preserves_absolute_clock_and_checks_predecessor(self):
        from experiments.cloud_development_search_v1.controller import validate_recovery
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)
            predecessor=base/'old'
            predecessor.mkdir()
            (predecessor/'evidence').write_text('original')
            root=base/'new'
            root.mkdir()
            write(root/'state.json',dict(started=10,deadline=time.time()+200))
            saved=json.loads((root/'state.json').read_text())
            marker=dict(version='cloud-development-recovery-v1',owner_authorized=True,predecessor=str(predecessor),
                        predecessor_hashes={'evidence':sha(predecessor/'evidence')},
                        inherited_started=saved['started'],inherited_deadline=saved['deadline'])
            write(root/'MIGRATION.json',marker)
            self.assertEqual(validate_recovery(root)['inherited_started'],10)
            (predecessor/'evidence').write_text('changed')
            with self.assertRaises(ValueError):validate_recovery(root)

    def test_completed_numerical_job_is_not_claimed(self):
        from research_search.orchestration.queue import claim
        with tempfile.TemporaryDirectory() as temp:
            store=Store(Path(temp),LIMITS)
            store.control('running')
            store.db.execute("INSERT INTO jobs VALUES('completed','candidate','{}','completed',NULL,NULL)")
            try:self.assertIsNone(claim(store))
            finally:store.close()

if __name__=='__main__':unittest.main()

class SavedCloudReplies(unittest.TestCase):
    def test_four_existing_cloud_replies_reuse_without_new_call(self):
        import shutil
        from experiments.cloud_development_search_v1.controller import call_role
        source=Path('/workspace/work/cloud48-run-v1')
        if not (source/'data/campaign.sqlite').is_file():
            self.skipTest('Original stopped Cloud run unavailable')
        roles=['initialization','learning','coordinator_select','proposal_critic']
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'data').mkdir()
            shutil.copyfile(source/'data/campaign.sqlite',root/'data/campaign.sqlite')
            shutil.copyfile(source/'events.jsonl',root/'events.jsonl')
            store=Store(root/'data',LIMITS)
            before=store.totals()['tokens']
            try:
                for role in roles:
                    label='round-01-'+role
                    for relative in [
                        Path('calls')/(label+'-request.json'),
                        Path('calls')/(label+'-exec')/'RECEIPT.json',
                        Path('replies')/(label+'.json')]:
                        target=root/relative
                        target.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(source/relative,target)
                    context=json.loads((root/'calls'/(label+'-request.json')).read_text())['context']
                    with patch('experiments.cloud_development_search_v1.controller.launch',side_effect=AssertionError('No transport')):
                        reply=call_role(root,{},store,{},root/'unused',1,role,context,time.time()+100)
                    self.assertEqual(reply,json.loads((source/'replies'/(label+'.json')).read_text()))
                self.assertEqual(store.totals()['tokens'],before)
            finally:store.close()
