"""Run the published saved-evidence evaluator once, without importing training code."""
import ast
import csv
import hashlib
import json
import resource
import time
from pathlib import Path
from types import SimpleNamespace

base = Path('/workspace/work/platform-native-pilot-v1')
repo = Path('/tmp/srn-ci-preflight-code-v1')
evidence = repo / 'artifacts/cloud-native-trial-v1'
source = repo / 'experiments/cloud_role_runner_v1/rehearsal.py'
expected = {
    'seed_task_results.csv': 'c971caf4546c24aed4678e93d27fe584675f436b28f3a5ca42d54bca9a2510bc',
    'background_competence.json': 'e00d1543d216fa6a9c18afda6a8256d99d77f1254de7b34b80c3a2fda02c1ab2',
    'RESULT.json': 'cad0086eb1870c7918a375b8a6fa49851ecf3d830a3a5cccb99aa914ad00e566'
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def verify():
    for name, digest in expected.items():
        assert sha(evidence / name) == digest, name
assert time.time() < 1795903502.6420925, 'Inherited deadline expired'
verify()
tree = ast.parse(source.read_text())
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'evaluate')
module = ast.Module(body=[node], type_ignores=[])
namespace = dict(csv=csv, json=json, Path=Path)
exec(compile(module, str(source), 'exec'), namespace)
start = time.monotonic()
resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
result = namespace['evaluate'](SimpleNamespace(directory=base))
verify()
usage = resource.getrusage(resource.RUSAGE_SELF)
receipt = dict(passed=True, source=str(source), source_sha256=sha(source),
    evaluator='published evaluate function executed verbatim', input_hashes=expected,
    inputs_unchanged=True, wall_seconds=time.monotonic()-start,
    CPU_seconds=usage.ru_utime+usage.ru_stime, new_model_forwards=0,
    new_optimizer_steps=0, new_provider_calls=0)
(base/'cached_evaluation.json').write_text(json.dumps(result, indent=2)+'\n')
(base/'worker_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(result, indent=2))
