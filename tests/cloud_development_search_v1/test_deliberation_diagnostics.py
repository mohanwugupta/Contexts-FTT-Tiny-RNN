import copy,csv,json,sqlite3,tempfile,unittest
from pathlib import Path
from experiments.cloud_native_trial_v1.control import DEFAULT
from experiments.cloud_development_search_v1.diagnostics import execute_requests,build_evidence_packet
from experiments.cloud_development_search_v1.predictions import prediction_schema,register_predictions,assess_predictions

class SavedEvidence(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'data/jobs').mkdir(parents=True)
        self.db=sqlite3.connect(self.root/'data/campaign.sqlite');self.addCleanup(self.db.close)
        self.db.executescript('CREATE TABLE nodes(id TEXT,proposal TEXT);CREATE TABLE jobs(id TEXT,candidate TEXT,payload TEXT,status TEXT);CREATE TABLE steps(job TEXT,k INT);')
        self.config=copy.deepcopy(DEFAULT);self.config['model']['centered']=True
        self.db.execute('INSERT INTO nodes VALUES(?,?)',('candidate',json.dumps(dict(config=self.config))))
        self.db.commit()
    def job(self,name,config,seed=1,ce=.8,status='completed'):
        payload=dict(config=config,seed=seed,kind='target',task=dict(task_id=0),identity='frozen',prior_sha='same-prior')
        self.db.execute('INSERT INTO jobs VALUES(?,?,?,?)',(name,'candidate',json.dumps(payload),status));self.db.commit()
        folder=self.root/'data/jobs'/name;folder.mkdir()
        with (folder/'metrics.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=['update','cue','ce','accuracy','correct_count']);w.writeheader()
            for u in [0,10,330]:w.writerow(dict(update=u,cue='C',ce=ce+u/1000,accuracy=.5,correct_count=3))
    def spec(self):return dict(update=10,metric='ce',cue='C',direction='less',aggregate='median',compare='DEFAULT',per_seed_criterion='all')
    def test_paired_negative_preserved(self):
        self.job('control',DEFAULT,ce=.2);self.job('candidate-job',self.config,ce=.8)
        result=assess_predictions(self.root,'candidate',[self.spec()])
        self.assertEqual(result['label'],'exploratory');self.assertAlmostEqual(result['assessments'][0]['paired_median'],.6)
        self.assertFalse(result['assessments'][0]['supported']);self.assertEqual(result['assessments'][0]['paired_cells'],1)
    def test_reject_paths_and_arbitrary_queries(self):
        for req in [dict(kind='python',candidate_id='candidate'),dict(kind='checkpoint_metrics',candidate_id='../x'),dict(kind='checkpoint_metrics',candidate_id='candidate',path='/etc/passwd')]:
            with self.assertRaises(ValueError):execute_requests(self.root,[req])
    def test_only_completed_and_sources(self):
        self.job('done',self.config);self.job('notdone',self.config,seed=2,status='failed')
        reply=execute_requests(self.root,[dict(kind='checkpoint_metrics',candidate_id='candidate',update=0,cue='C')])[0]
        self.assertEqual(len(reply['data']['rows']),1);self.assertTrue(reply['sources']);self.assertEqual(reply['data']['rows'][0]['seed'],1)
        self.assertEqual(build_evidence_packet(self.root)['mode'],'saved_only')
    def test_registration_exclusive_and_not_retroactive(self):
        registration=register_predictions(self.root,'candidate',[self.spec()],registered_at=100)
        self.assertTrue(registration['prospective'])
        with self.assertRaises(FileExistsError):register_predictions(self.root,'candidate',[self.spec()])
        self.job('done',self.config)
        assessed=assess_predictions(self.root,'candidate',[self.spec()],registration=registration)
        self.assertEqual(assessed['label'],'prospective');self.assertEqual(assessed['assessments'][0]['status'],'missing_paired_data')
    def test_old_results_never_preregistered(self):
        self.job('old',self.config)
        registration=register_predictions(self.root,'candidate',[self.spec()],registered_at=1)
        self.assertFalse(registration['prospective'])
        self.assertEqual(assess_predictions(self.root,'candidate',[self.spec()],registered_at=1)['label'],'exploratory')
    def test_schema_bounds(self):
        import jsonschema
        jsonschema.validate([self.spec()],prediction_schema())
        bad=self.spec();bad['update']=331
        with self.assertRaises(jsonschema.ValidationError):jsonschema.validate([bad],prediction_schema())
    def test_mismatched_tasks_not_paired(self):
        self.job('control',DEFAULT);self.job('new',self.config)
        p=json.loads(self.db.execute("SELECT payload FROM jobs WHERE id='new'").fetchone()[0]);p['task']['path']=[0,1]
        self.db.execute("UPDATE jobs SET payload=? WHERE id='new'",(json.dumps(p),));self.db.commit()
        assessed=assess_predictions(self.root,'candidate',[self.spec()])['assessments'][0]
        self.assertEqual(assessed['status'],'missing_paired_data');self.assertEqual(assessed['paired_cells'],0)
    def test_forged_registration_rejected(self):
        with self.assertRaises(ValueError):assess_predictions(self.root,'candidate',[self.spec()],registration={'prospective':True})
    def test_symlink_evidence_refused(self):
        self.job('new',self.config)
        p=self.root/'data/jobs/new/metrics.csv';p.unlink();p.symlink_to('/etc/passwd')
        with self.assertRaises(ValueError):execute_requests(self.root,[dict(kind='checkpoint_metrics',candidate_id='candidate')])
    def test_optional_actual_saved_data(self):
        import os
        root=os.environ.get('CLOUD48_SAVED_EVIDENCE')
        if not root:self.skipTest('Set CLOUD48_SAVED_EVIDENCE for saved-data read-only smoke')
        p=build_evidence_packet(root)
        self.assertLessEqual(len(json.dumps(p)),10000);self.assertTrue(p['receipt']['read_only'])
        self.assertFalse(p['receipt']['training']);self.assertGreater(p['receipt']['rows_read'],0)
    def test_true_gains_use_each_arms_initial_value(self):
        self.job('control',DEFAULT,ce=.2);self.job('candidate-job',self.config,ce=.8)
        spec=self.spec();spec['metric']='ce_gain'
        result=assess_predictions(self.root,'candidate',[spec])['assessments'][0]
        self.assertAlmostEqual(result['paired_median'],0.,places=12)
        self.assertAlmostEqual(result['paired_rows'][0]['ce_gain_candidate_minus_DEFAULT'],0.)
        spec['metric']='accuracy_gain'
        self.assertAlmostEqual(assess_predictions(self.root,'candidate',[spec])['assessments'][0]['paired_median'],0.)
    def test_compaction_preserves_exact_artifact(self):
        from experiments.cloud_development_search_v1.diagnostics import compact_responses
        self.job('control',DEFAULT);self.job('new',self.config)
        full=execute_requests(self.root,[dict(kind='paired_gains',candidate_id='candidate',update=10,cue='C')])
        view=compact_responses(self.root,full,round_number=1)
        self.assertLessEqual(len(json.dumps(view)),6000)
        self.assertEqual(view[0]['data']['rows'],full[0]['data']['rows'])
        saved=json.loads((self.root/view[0]['full_result']['path']).read_text())
        self.assertEqual(saved,full[0]);self.assertTrue(view[0]['full_result']['sha256'])
    def test_evidence_packet_five_kilobytes(self):
        self.job('control',DEFAULT);self.job('new',self.config)
        self.assertLessEqual(len(json.dumps(build_evidence_packet(self.root)).encode()),5000)
    def test_compaction_broad_batch_bound_and_omission(self):
        from experiments.cloud_development_search_v1.diagnostics import compact_responses
        self.job('control',DEFAULT);self.job('new',self.config)
        full=execute_requests(self.root,[dict(kind='checkpoint_metrics',candidate_id='candidate')])
        full[0]['data']['rows']*=300
        view=compact_responses(self.root,full,round_number=2)
        self.assertLessEqual(len(json.dumps(view)),6000);self.assertTrue(view[0]['raw_rows_omitted']);self.assertIn('omitted',view[0]['omission'])
    def test_missing_stepzero_gain_unassessed(self):
        self.job('control',DEFAULT);self.job('new',self.config)
        path=self.root/'data/jobs/new/metrics.csv';lines=path.read_text().splitlines();path.write_text('\n'.join([lines[0]]+[line for line in lines[1:] if not line.startswith('0,')])+'\n')
        spec=self.spec();spec['metric']='ce_gain';result=assess_predictions(self.root,'candidate',[spec])['assessments'][0]
        self.assertEqual(result['status'],'missing_paired_data');self.assertIsNone(result['supported']);self.assertEqual(result['missing_nonfinite'],1)
    def test_default_is_not_target_intervention(self):
        response=execute_requests(self.root,[dict(kind='competence_breakdown',candidate_id='matched-control')])[0]
        self.assertFalse(response['data']['target_only_change']);self.assertTrue(response['data']['competence_shared_with_DEFAULT'])

    def test_late_round_queries_and_exact_artifacts(self):
        from experiments.cloud_development_search_v1.diagnostics import compact_responses
        self.job('control',DEFAULT,ce=.2);self.job('candidate-job',self.config,ce=.8)
        for number in [25,26,300]:
            full=execute_requests(self.root,[dict(kind='paired_gains',candidate_id='candidate',update=10,cue='C')],round_number=number)
            view=compact_responses(self.root,full,round_number=number,max_chars=4000)
            self.assertEqual(view[0]['data']['rows'],full[0]['data']['rows'])
            self.assertEqual(json.loads((self.root/view[0]['full_result']['path']).read_text()),full[0])
            self.assertIn('round%02d'%number,view[0]['full_result']['path'])
        for invalid in [0,301,-1,True,26.5,'26']:
            with self.assertRaises(ValueError):execute_requests(self.root,[dict(kind='candidate_summary',candidate_id='candidate')],round_number=invalid)
            with self.assertRaises(ValueError):compact_responses(self.root,full,round_number=invalid)
