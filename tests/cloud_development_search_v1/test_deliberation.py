"""Bounded protocol tests use deterministic callbacks, never model/training calls."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.cloud_development_search_v1 import deliberation as d
from experiments.cloud_development_search_v1.controller import DEFAULT, classify_proposal


class MeteredFailure(RuntimeError):
    pass


def proposal(index):
    config = copy.deepcopy(DEFAULT)
    changes = [('model', 'centered', True), ('model', 'hidden_dim', 32),
               ('model', 'nominal_scale', .5), ('target', 'readout_initial_multiplier', .5)]
    group, key, value = changes[index]
    config[group][key] = value
    return dict(id='pitch-%d' % index, hypothesis='prospective mechanism', prediction='future effect',
                alternative='another explanation', config=config,
                prediction_spec={'prospective': True}, diagnostic_requests=[])


class ProtocolTests(unittest.TestCase):
    def setup_round(self, root, fail=None, diagnostic=False):
        calls, evaluations, queries = [], [], []
        pitches = {role: proposal(i) for i, role in enumerate(d.PROPOSER_ROLES)}
        def call(label, role, context):
            calls.append((label, role, copy.deepcopy(context)))
            if role == fail:
                raise MeteredFailure('metered bad output')
            if role == 'delib_pi_diagnostics':
                return dict(diagnostic_requests=[{'kind': 'saved'}] if diagnostic else [],
                            reason='inspect saved evidence', open_questions=['competence?'])
            if role in pitches:
                return pitches[role]
            if role == 'delib_comparison_critic':
                return dict(comparison='compare discrimination', explanations=['weak fit', 'context mismatch'],
                            feedback='preserve prospective tests')
            if role == 'delib_pool_revision':
                return {'proposals': list(pitches.values()), 'reason': 'single revision'}
            if role in ['delib_pi_select', 'delib_pi_select_final']:
                return dict(action='diagnostic' if diagnostic and role.endswith('select') else 'select',
                            selected='pitch-0', reason='maximum information', diagnostic_requests=[{'kind':'saved'}] if diagnostic and role.endswith('select') else [],
                            open_questions=['uncertainty'], information_gain='separates explanations')
            if role == 'delib_result_critic':
                return dict(failed_prediction='unassessed', explanations=['weak fit','context mismatch'],
                            cheapest_followup='saved audit', recommendation='review')
            if role == 'delib_pi_decision':
                return dict(decision='revise', reason='inconclusive', next_hypothesis='prospective next test', open_questions=['competence?'])
            raise AssertionError(role)
        callbacks = dict(call_role=call, classify_proposal=classify_proposal,
                         evaluate_candidate=lambda c: evaluations.append(c) or {'classification': 'background_inconclusive'},
                         recoverable_role_error=MeteredFailure,
                         diagnostic_packet=lambda: {'saved': True},
                         execute_requests=lambda q: queries.append(q) or {'saved_only': True},
                         validate_prediction=lambda p: p,
                         register_predictions=lambda *args: {'registered': True},
                         assess_predictions=lambda *args: {'status': 'unassessed'})
        return callbacks, calls, evaluations, queries

    def run_protocol(self, root, callbacks, history=None, seen=None):
        return d.run_round(root, {}, None, None, None, 9, history or [],
                           seen if seen is not None else set(), float('inf'), callbacks)

    def test_order_prospective_predictions_and_backlog(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            callbacks, calls, evaluations, _ = self.setup_round(root)
            out = self.run_protocol(root, callbacks, [{'round': n, 'status':'saved'} for n in range(8)])
            roles = [c[1] for c in calls]
            self.assertEqual(roles[:5], ['delib_pi_diagnostics', *d.PROPOSER_ROLES])
            self.assertLess(roles.index('delib_comparison_critic'), roles.index('delib_pool_revision'))
            self.assertEqual(len(evaluations), 1)
            self.assertTrue(evaluations[0]['prediction_spec']['prospective'])
            self.assertEqual(len(calls[1][2]['history_summary']), 8)
            backlog = d.read(root/'DELIBERATION_BACKLOG.json')['proposals']
            self.assertEqual(sum(p['status']=='backlog' for p in backlog), 3)
            self.assertFalse(out['stop'])

    def test_one_additional_diagnostic_and_no_role_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks, calls, evaluations, queries = self.setup_round(Path(temp), diagnostic=True)
            self.run_protocol(Path(temp), callbacks)
            self.assertEqual(len(queries), 2)
            self.assertEqual(len(calls), len(set(c[0] for c in calls)))
            self.assertEqual(len(evaluations), 1)

    def test_recoverable_pitch_does_not_kill_pool_or_reappear_in_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks, calls, evaluations, _ = self.setup_round(Path(temp), fail='delib_initialization')
            result = self.run_protocol(Path(temp), callbacks)
            self.assertEqual(len(evaluations), 0)  # PI selected failed pitch, fail closed.
            self.assertEqual(result['history_entry']['status'], 'selection_unavailable')
            self.assertEqual(sum(c[1]=='delib_initialization' for c in calls), 1)

    def test_unknown_accounting_error_propagates(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks, _, _, _ = self.setup_round(Path(temp))
            callbacks['call_role'] = lambda *args: (_ for _ in ()).throw(RuntimeError('unknown usage'))
            with self.assertRaisesRegex(RuntimeError, 'unknown usage'):
                self.run_protocol(Path(temp), callbacks)

    def test_duplicate_selected_configuration_never_evaluates(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks, _, evaluations, _ = self.setup_round(Path(temp))
            result = self.run_protocol(Path(temp), callbacks, seen={d.fingerprint(proposal(0)['config'])})
            self.assertEqual(evaluations, [])
            self.assertEqual(result['history_entry']['status'], 'selection_unavailable')

    def test_phase_resume_reuses_immutable_role_adapter_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            callbacks, calls, _, _=self.setup_round(root)
            first=self.run_protocol(root, callbacks)
            original=copy.deepcopy(calls)
            callbacks2, calls2, _, _=self.setup_round(root)
            second=self.run_protocol(root, callbacks2)
            self.assertEqual(first, second)
            self.assertEqual(original, calls2)


    def test_registration_order_and_saved_phases_are_not_reexecuted(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            callbacks, calls, _, _=self.setup_round(root, diagnostic=True)
            order=[]
            callbacks['register_candidate']=lambda c: order.append('candidate')
            callbacks['register_predictions']=lambda *a: order.append('prediction') or {'registered': True}
            callbacks['evaluate_candidate']=lambda c: order.append('evaluate') or {'classification':'unassessed'}
            callbacks['assess_predictions']=lambda *a: order.append('assess') or {'status':'unassessed'}
            first=self.run_protocol(root,callbacks)
            self.assertEqual(order,['candidate','prediction','evaluate','assess'])
            callbacks['execute_requests']=lambda *a: self.fail('Saved diagnostics reran')
            callbacks['register_predictions']=lambda *a: self.fail('Saved registration reran')
            callbacks['evaluate_candidate']=lambda *a: self.fail('Saved compute reran')
            callbacks['assess_predictions']=lambda *a: self.fail('Saved assessment reran')
            self.assertEqual(first,self.run_protocol(root,callbacks))

    def test_failed_comparison_retains_valid_pool_in_backlog(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            callbacks,_,evaluations,_=self.setup_round(root,fail='delib_comparison_critic')
            out=self.run_protocol(root,callbacks)
            self.assertEqual(out['history_entry']['status'],'comparison_critic_unavailable')
            self.assertEqual(len(d.read(root/'DELIBERATION_BACKLOG.json')['proposals']),4)
            self.assertEqual(evaluations,[])

    def test_failed_revision_uses_valid_original_pool(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks,_,evaluations,_=self.setup_round(Path(temp),fail='delib_pool_revision')
            self.run_protocol(Path(temp),callbacks)
            self.assertEqual(len(evaluations),1)

    def test_repeated_pi_query_request_ends_without_training(self):
        with tempfile.TemporaryDirectory() as temp:
            callbacks,_,evaluations,queries=self.setup_round(Path(temp),diagnostic=True)
            original=callbacks['call_role']
            def call(label,role,context):
                value=original(label,role,context)
                if role=='delib_pi_select_final':
                    value['action']='diagnostic'
                return value
            callbacks['call_role']=call
            out=self.run_protocol(Path(temp),callbacks)
            self.assertEqual(len(queries),2)
            self.assertEqual(evaluations,[])
            self.assertEqual(out['history_entry']['status'],'selection_unavailable')

    def test_two_and_four_proposal_pools_share_bounded_workflow(self):
        for size in (2,4):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as temp:
                root=Path(temp)
                callbacks,calls,evaluations,_=self.setup_round(root)
                d.run_round(root, {'proposal_pool_size':size}, None,None,None,9,[],set(),float('inf'),callbacks)
                self.assertEqual(sum(c[1] in d.PROPOSER_ROLES for c in calls),size)
                self.assertEqual(sum(c[1]=='delib_pool_revision' for c in calls),1)
                self.assertEqual(len(evaluations),1)

    def test_optional_observability_records_pitches_revisions_and_unavailable(self):
        for fail,valid in [(None,4),('delib_initialization',3)]:
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as temp:
                callbacks,_,_,_=self.setup_round(Path(temp),fail=fail)
                events=[]
                callbacks['record_event']=lambda kind,value:events.append((kind,value))
                self.run_protocol(Path(temp),callbacks)
                self.assertEqual(sum(k=='proposal' for k,v in events),valid)
                self.assertEqual(sum(k=='proposal_revised' for k,v in events),valid)
                self.assertEqual(sum(k=='proposal_unavailable' for k,v in events),4-valid)
                for kind,value in events:
                    self.assertEqual(value['round'],9)
                    self.assertEqual(value['protocol'],'deliberation-v1')
                    self.assertIn(value['role'],d.PROPOSER_ROLES)
                    if kind=='proposal_revised':self.assertIn('config_hash',value)

    def test_actual_saved_packet_fits_role_context_packer(self):
        import csv
        import json
        import sqlite3
        from experiments.cloud_development_search_v1.controller import rich_context
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'data/jobs').mkdir(parents=True)
            with sqlite3.connect(root/'data/campaign.sqlite') as db:
                db.executescript('CREATE TABLE nodes(id TEXT,proposal TEXT); CREATE TABLE jobs(id TEXT,candidate TEXT,payload TEXT,status TEXT); CREATE TABLE steps(job TEXT,k INT);')
                db.execute('INSERT INTO nodes VALUES(?,?)',('archived',json.dumps(proposal(0))))
                for arm,config in [('control',DEFAULT),('candidate',proposal(0)['config'])]:
                    for seed in (21000,21001):
                        for task in range(4):
                            job='%s-%s-%s'%(arm,seed,task)
                            payload=dict(config=config,seed=seed,kind='target',task=dict(task_id=task),identity='frozen',prior_sha='saved')
                            db.execute('INSERT INTO jobs VALUES(?,?,?,?)',(job,'archived',json.dumps(payload),'completed'))
                            folder=root/'data/jobs'/job
                            folder.mkdir()
                            with (folder/'metrics.csv').open('w') as stream:
                                writer=csv.DictWriter(stream,fieldnames=['update','cue','ce','accuracy','correct_count'])
                                writer.writeheader()
                                for update in (0,10,330):
                                    for cue in ('A','B','C','Mixed-average','NoContext'):
                                        writer.writerow(dict(update=update,cue=cue,ce=.8,accuracy=.5,correct_count=3))
            callbacks,calls,_,_=self.setup_round(root)
            del callbacks['diagnostic_packet']
            del callbacks['execute_requests']
            original=callbacks['call_role']
            sizes={}
            def call(label,role,context):
                sizes[role]=len(json.dumps(rich_context(context)))
                value=original(label,role,context)
                if role=='delib_pi_diagnostics':
                    value['diagnostic_requests']=[dict(kind='checkpoint_metrics',candidate_id='archived',update=330,cue='C')]
                return value
            callbacks['call_role']=call
            history=[dict(round=n,proposal=proposal(0),result=dict(classification='background_inconclusive',arms={}),decision=dict(decision='revise',reason='inconclusive')) for n in range(8)]
            self.run_protocol(root,callbacks,history)
            self.assertEqual(len(sizes),10)
            self.assertTrue(all(size<=16000 for size in sizes.values()),sizes)

    def test_schemas_use_real_prediction_and_diagnostic_grammars(self):
        import jsonschema
        from experiments.cloud_development_search_v1.predictions import prediction_schema
        for role in [*d.PROPOSER_ROLES,'delib_pi_diagnostics','delib_comparison_critic',
                     'delib_pool_revision','delib_pi_select','delib_pi_select_final',
                     'delib_result_critic','delib_pi_decision']:
            schema=d.schema_for(role)
            jsonschema.Draft202012Validator.check_schema(schema)
            if role in d.PROPOSER_ROLES:
                self.assertEqual(schema['properties']['prediction_spec'],prediction_schema())
            if role.startswith('delib_pi_'):
                self.assertIn('addressed_message_ids',schema['required'])
        request=dict(kind='checkpoint_metrics',candidate_id='matched-control',update=330,cue='Mixed-average')
        jsonschema.validate([request],d._requests_schema())

    def test_empty_pool_warns_and_skips_unnecessary_calls_without_stopping(self):
        from research_search.common import fingerprint
        with tempfile.TemporaryDirectory() as temp:
            callbacks,calls,evaluations,_=self.setup_round(Path(temp))
            out=self.run_protocol(Path(temp),callbacks,seen={fingerprint(proposal(i)['config']) for i in range(4)})
            self.assertEqual(out['history_entry']['status'],'empty_pool_warning')
            self.assertFalse(out['stop'])
            self.assertEqual(len(calls),5)
            self.assertFalse(evaluations)
