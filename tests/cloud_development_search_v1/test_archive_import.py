"""Read-only import validation of the already published native trial."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.cloud_development_search_v1.controller import import_archive,LIMITS,ROOT
from experiments.cloud_native_trial_v1.control import HERE
from research_search.orchestration.store import Store


class PublishedArchiveImport(unittest.TestCase):
    def test_real_archive_maps_all32jobs_without_new_optimizer_work(self):
        archive=ROOT/'artifacts/cloud-native-trial-v1'
        if not (archive/'results.zip.part-00').is_file():
            self.skipTest('Published archive not available')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'data').mkdir()
            definition=dict(version='cloud-development-search-v1',new_run=True,
                            output_root=str(root.resolve()),
                            development=json.loads((HERE/'assets/development.json').read_text()))
            (root/'definition.json').write_text(json.dumps(definition))
            store=Store(root/'data',LIMITS)
            store.control('running')
            try:
                records=import_archive(root,store,archive)
                self.assertEqual(len(records),32)
                self.assertEqual(sum(r['original_optimizer_attempts'] for r in records),159120)
                self.assertEqual(store.totals()['optimizer_steps'],0)
                self.assertEqual(store.db.execute("SELECT count(*) FROM jobs WHERE status='completed'").fetchone()[0],32)
                targets=[r for r in records if r['kind']=='target']
                self.assertEqual(len(targets),16)
                sample=json.loads((root/'data/jobs'/targets[0]['job']/'evaluation.json').read_text())
                self.assertIn('original_early_phenotype',sample)
                self.assertIn('NoContext_useful',sample)
                self.assertEqual(json.loads((root/'IMPORTED_CACHE.json').read_text())['new_optimizer_attempts'],0)
            finally:
                store.close()
