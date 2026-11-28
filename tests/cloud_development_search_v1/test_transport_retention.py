import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('retention', str(Path(__file__).resolve().parents[2] / 'scripts/cloud48_transport_retention.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RetentionTests(unittest.TestCase):
    def fixture(self, temporary):
        base = Path(temporary)
        root, source = base / 'newrun', base / 'runtime_source'
        root.mkdir()
        source.mkdir()
        (root / 'data').mkdir()
        (root / 'calls').mkdir()
        (source / 'codex').write_bytes(b'verified CLI')
        expected = module.sha(source / 'codex')
        runtime = base / 'RUNTIME.json'
        runtime.write_text(json.dumps(dict(source=str(source), source_hashes=dict(codex=expected))))
        (root / 'definition.json').write_text(json.dumps(dict(version='cloud-development-search-v1',new_run=True,
            output_root=str(root),runtime=str(runtime),runtime_sha256=module.sha(runtime))))
        (root / 'state.json').write_text('{"status":"running"}')
        return root, runtime, source

    def call(self, root, name, removed=None, content=b'verified CLI'):
        call = root / 'calls' / name
        binary = call / 'stage' / 'source' / 'codex'
        binary.parent.mkdir(parents=True)
        binary.write_bytes(content)
        (binary.parent / 'script.py').write_bytes(b'preserve all code')
        if removed is not None:
            (call / 'RECEIPT.json').write_text(json.dumps(dict(resources_removed=removed)))
        return call, binary

    def test_only_terminal_exact_duplicate_removed_and_repeat_safe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, runtime, source = self.fixture(temporary)
            call, done = self.call(root, 'done', True)
            _, active = self.call(root, 'active')
            _, pending = self.call(root, 'pending', False)
            result = module.run(root, runtime, once=True)
            self.assertEqual(result['cleanup_bytes'], len(b'verified CLI'))
            self.assertFalse(done.exists())
            self.assertTrue(active.exists() and pending.exists())
            self.assertEqual((source / 'codex').read_bytes(), b'verified CLI')
            self.assertEqual((done.parent / 'script.py').read_bytes(), b'preserve all code')
            reference = module.read(call / 'SOURCE_BINARY_REFERENCE.json')
            self.assertTrue(reference['source_validated'])
            self.assertEqual(module.run(root,runtime,once=True)['cleanup_bytes'],len(b'verified CLI'))

    def test_altered_staged_or_original_binary_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, runtime, source = self.fixture(temporary)
            _, binary = self.call(root, 'altered', True, b'changed')
            result = module.run(root,runtime,once=True)
            self.assertTrue(binary.exists())
            self.assertEqual(len(result['errors']),1)
            (source / 'codex').write_bytes(b'changed original')
            with self.assertRaises(ValueError):
                module.run(root,runtime,once=True)

    def test_symlink_and_historical_definition_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,runtime,source = self.fixture(temporary)
            _, binary = self.call(root,'link',True)
            binary.unlink()
            binary.symlink_to(source / 'codex')
            self.assertEqual(len(module.run(root,runtime,once=True)['errors']),1)
            self.assertTrue(binary.is_symlink())
            definition = module.read(root / 'definition.json')
            definition['new_run'] = False
            (root / 'definition.json').write_text(json.dumps(definition))
            with self.assertRaises(ValueError):
                module.run(root,runtime,once=True)

    def test_conflicting_reference_keeps_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root,runtime,_ = self.fixture(temporary)
            call,binary = self.call(root,'conflict',True)
            (call / 'SOURCE_BINARY_REFERENCE.json').write_text('{}')
            self.assertEqual(len(module.run(root,runtime,once=True)['errors']),1)
            self.assertTrue(binary.exists())


if __name__ == '__main__':
    unittest.main()
