import copy
import unittest

from experiments.cloud_development_search_v1.controller import (
    DEFAULT, validate_proposal, weekly_usage, job_specs,
)

class DevelopmentContracts(unittest.TestCase):
    def test_quota_requires_weekly_window(self):
        self.assertEqual(weekly_usage({'ordinary_usage_allowed':True,'buckets':{
            'codex':{'primary':{'usedPercent':5,'windowDurationMins':300},
                     'secondary':{'usedPercent':58,'windowDurationMins':10080}}}}),58)
        with self.assertRaises(ValueError):
            weekly_usage({'ordinary_usage_allowed':None,'buckets':{}})
        with self.assertRaises(ValueError):
            weekly_usage({'ordinary_usage_allowed':True,'buckets':{'x':{
                'primary':{'usedPercent':5,'windowDurationMins':300}}}})

    def test_single_registered_mechanism_and_unique_config(self):
        proposal=dict(id='candidate-1',hypothesis='test',prediction='test',
                      alternative='test',config=copy.deepcopy(DEFAULT))
        proposal['config']['model']['centered']=True
        self.assertEqual(validate_proposal(proposal)['config'],proposal['config'])
        proposal['config']['model']['gate']=True
        with self.assertRaises(ValueError):
            validate_proposal(proposal)

    def test_target_changes_reuse_prior_but_not_target(self):
        a=copy.deepcopy(DEFAULT)
        b=copy.deepcopy(DEFAULT)
        b['target']['readout_initial_multiplier']=.5
        library={'background':[{'episode':1,'paths':[[0,1,2,0,3,1,2,3]],
                               'updates':[]}], 'competence':[]}
        tasks=[{'task_id':'task00','path':[0,1,2,0,3,1,2,3],
                'context_assignment':['A','B']}]
        old=job_specs(a,21000,library,tasks,'seal')
        new=job_specs(b,21000,library,tasks,'seal')
        self.assertEqual(old[0][0],new[0][0])
        self.assertNotEqual(old[-1][0],new[-1][0])

if __name__=='__main__':unittest.main()

class ArchiveImportContracts(unittest.TestCase):
    def test_unregistered_archive_is_refused_before_ledger_open(self):
        import tempfile
        from pathlib import Path
        from experiments.cloud_development_search_v1.controller import import_archive
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            archive=root/'archive'
            archive.mkdir()
            (archive/'FILES.json').write_text('{"zip_sha256":"invalid","files":{}}')
            with self.assertRaises(ValueError):
                import_archive(root,None,archive)
            self.assertFalse((root/'data').exists())

class QuotaAndProtocolContracts(unittest.TestCase):
    def test_cumulative_weekly_allowance_survives_reset(self):
        from experiments.cloud_development_search_v1.controller import advance_allowance
        first=advance_allowance(None,{'usedPercent':60,'resetsAt':100},58)
        self.assertEqual(first['spent'],2)
        second=advance_allowance(first,{'usedPercent':69,'resetsAt':100},58)
        self.assertEqual(second['spent'],11)
        reset=advance_allowance(second,{'usedPercent':5,'resetsAt':200},58)
        self.assertEqual(reset['spent'],16)
        with self.assertRaises(ValueError):
            advance_allowance(second,{'usedPercent':65,'resetsAt':100},58)

    def test_full_prior_and_nullable_recurrence(self):
        from experiments.cloud_development_search_v1.controller import role_schema
        proposal=dict(id='candidate-2',hypothesis='test',prediction='test',
                      alternative='test',config=copy.deepcopy(DEFAULT))
        proposal['config']['prior']['episodes']=100
        with self.assertRaises(ValueError):
            validate_proposal(proposal)
        schema=role_schema('initialization')
        self.assertIn('null',schema['properties']['config']['properties']['model']['properties']['recurrent_norm']['type'])
