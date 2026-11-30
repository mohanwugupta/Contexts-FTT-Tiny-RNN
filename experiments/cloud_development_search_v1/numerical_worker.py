"""One queued native numerical job inside a credential-free restricted container."""
import contextlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

sys.path[:0]=["/workspace","/workspace/src"]


def make_outputs_readable(root):
    """Share worker-owned outputs; host-owned mount roots remain untouched."""
    for path in [root, *root.rglob("*")]:
        if not path.is_symlink() and path.stat().st_uid == os.geteuid():
            path.chmod(0o777 if path.is_dir() else 0o666)


def write_result_receipt(receipt, result):
    receipt.write_text(json.dumps(result,indent=2)+"\n")
    if receipt.stat().st_uid == os.geteuid():
        receipt.chmod(0o666)


def main():
    job_id=sys.argv[1]
    cap=int(sys.argv[2])
    lease_token=sys.argv[3] if len(sys.argv)==4 else None
    os.environ.clear()
    os.environ.update(PATH="/usr/local/bin:/usr/bin:/bin",HOME="/tmp",TMPDIR="/tmp",
        LANG="C.UTF-8",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
        MPLCONFIGDIR="/tmp/mpl",PYTHONDONTWRITEBYTECODE="1",
        RESEARCH_CPU_SECONDS=str(cap),RESEARCH_WALL_SECONDS=str(cap+600))
    root=Path("/trial")
    receipt=root/"worker_receipts"/job_id/"RESULT.json"
    receipt.parent.mkdir(parents=True,exist_ok=True)
    began=time.process_time()
    result=dict(passed=False,job=job_id)
    try:
        from experiments.worker_isolation_preflight_v1.container_probe import probe
        from experiments.worker_isolation_preflight_v1.preflight import verify_checks
        stream=io.StringIO()
        with contextlib.redirect_stdout(stream):
            probe()
        proof=json.loads(stream.getvalue())
        verify_checks(proof["checks"])
        result["isolation"]=proof
        try:Path("/workspace/STAGED_FILES.json").write_text("DENIED")
        except OSError as error:
            if error.errno not in [13,30]:raise
        else:raise RuntimeError("Source mount writable")
        sys.path.insert(0,"/deps")
        from research_search.common import read,sha
        for rel,digest in read("/workspace/STAGED_FILES.json").items():
            if sha(Path("/workspace")/rel)!=digest:
                raise RuntimeError("Source changed "+rel)
        from research_search.orchestration.store import Store
        from research_search.runners import evaluate
        from experiments.cloud_native_trial_v1.worker import guarded_runtime
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        evaluate.NativeRuntime=guarded_runtime(evaluate.NativeRuntime)
        if lease_token:
            import functools
            from experiments.cloud_development_search_v1.parallel import WorkerStore
            Store=functools.partial(WorkerStore,job=job_id,token=lease_token)
            evaluate.Store=Store
        store=Store(root,read(root/"budgets.json"))
        job=dict(store.db.execute("SELECT * FROM jobs WHERE id=?",(job_id,)).fetchone())
        store.close()
        if json.loads(job["payload"])["config"]["model"]["activation"]!="linear":
            raise ValueError("This run is restricted to linear recurrent models")
        output=evaluate.execute(root,job)
        result.update(output,isolation=proof)
        if output.get("passed") is not True:
            raise RuntimeError("Native evaluator did not complete")
    except BaseException as error:
        result.update(passed=False,error=repr(error),traceback=traceback.format_exc())
    finally:
        result["cpu_seconds"]=time.process_time()-began
        try:
            if lease_token:
                for directory in [root/"jobs"/job_id,receipt.parent]:
                    if directory.exists():make_outputs_readable(directory)
            else:make_outputs_readable(root)
        except BaseException as error:
            result.update(passed=False,cleanup_error=repr(error),cleanup_traceback=traceback.format_exc())
        write_result_receipt(receipt,result)
    return 0 if result["passed"] else 3


if __name__=="__main__":
    raise SystemExit(main())
