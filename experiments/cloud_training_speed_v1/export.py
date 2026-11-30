"""Export small, credential-free benchmark receipts; exclude ledgers/checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path


def export(source,destination):
    source=Path(source);destination=Path(destination)
    if destination.exists():raise ValueError('Fresh receipt directory required')
    summary=json.loads((source/'RESULTS.json').read_text())
    assert summary['all_trajectory_optimizer_rng_prediction_digests_equal']
    destination.mkdir(parents=True)
    manifests={}
    for name in ['PLAN.json','RESULTS.json','BENCHMARK_SOURCE_HASHES.json']:
        payload=(source/name).read_bytes();(destination/name).write_bytes(payload)
        manifests[name]=hashlib.sha256(payload).hexdigest()
    checks=[]
    for case in summary['cases']:
        for worker in summary['cases'][case]['workers']:
            seed=worker['seed'];result_path=source/case/f'RESULT-{seed}.json'
            result=json.loads(result_path.read_text())
            process=json.loads((source/case/f'PROCESS-{seed}.json').read_text())
            assert result['passed'] and result['restart_verified'] and result['accounting_audit_passed']
            assert process['resources_removed'] and process['returncode']==0
            checks.append(dict(case=case,seed=seed,worker_result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
                update_digests=len(result['step_state_digests']),trajectory_digest=hashlib.sha256(json.dumps(result['step_state_digests'],sort_keys=True).encode()).hexdigest(),
                isolation=result['isolation'],restart_verified=result['restart_verified'],accounting_audit_passed=result['accounting_audit_passed'],process=process))
    (destination/'RECEIPTS.json').write_text(json.dumps(dict(source=str(source),files=manifests,workers=checks),indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();export(args.source,args.out)


if __name__=='__main__':main()
