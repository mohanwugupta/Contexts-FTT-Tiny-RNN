"""Read-only bootstrap executes generated code only after containment is active."""
import os,sys,json,resource,ctypes,contextlib,io,importlib.util,time
from pathlib import Path

def main():
 started=time.monotonic()
 os.environ.clear();os.environ.update(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',TMPDIR='/tmp',LANG='C.UTF-8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR='/tmp/mpl')
 sys.path[:0]=['/deps','/baseline','/baseline/src']
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 from experiments.worker_isolation_preflight_v1.container_probe import probe
 from experiments.worker_isolation_preflight_v1.preflight import verify_checks
 text=io.StringIO()
 with contextlib.redirect_stdout(text):probe()
 isolation=json.loads(text.getvalue());verify_checks(isolation['checks'])
 # Deny process/thread creation and all signals after trusted imports. Original
 # probe already denies networking, exec, ptrace and cross-process memory calls.
 libc=ctypes.CDLL(None,use_errno=True);libc.prctl(4,0,0,0,0)
 class F(ctypes.Structure):_fields_=[('code',ctypes.c_ushort),('jt',ctypes.c_ubyte),('jf',ctypes.c_ubyte),('k',ctypes.c_uint32)]
 class P(ctypes.Structure):_fields_=[('length',ctypes.c_ushort),('filters',ctypes.POINTER(F))]
 rules=[F(0x20,0,0,0)]
 for n in [56,57,58,62,129,200,234,297,424,435]:rules += [F(0x15,0,1,n),F(0x06,0,0,0x50001)]
 rules.append(F(0x06,0,0,0x7fff0000));array=(F*len(rules))(*rules)
 if libc.prctl(22,2,ctypes.byref(P(len(rules),array)),0,0):raise RuntimeError('Process restrictions failed')
 Path('/output/ISOLATION.json').write_text(json.dumps(isolation))
 resource.setrlimit(resource.RLIMIT_AS,(3*1024**3,3*1024**3))
 request=json.loads(Path('/request/REQUEST.json').read_text())
 spec=importlib.util.spec_from_file_location('experiment','/program/experiment.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 if request['mode']=='evaluate':result=module.predict(request['request'],'/checkpoint')
 else:
  usage=resource.getrusage(resource.RUSAGE_SELF)
  budget=dict(cpu_seconds=request['cpu_seconds'],remaining_cpu_seconds=max(0,request['cpu_seconds']-usage.ru_utime-usage.ru_stime-2),wall_seconds=request['wall_seconds'],remaining_wall_seconds=max(0,request['wall_seconds']-(time.monotonic()-started)-2))
  result=module.run(dict(request['request'],mode=request['mode'],parent_checkpoint='/checkpoint',budget=budget),'/output')
 # This output remains untrusted; only host evaluator computes common scores.
 Path('/output/RETURN.json').write_text(json.dumps(result,allow_nan=False))
 Path('/output/ISOLATION.json').write_text(json.dumps(isolation))
if __name__=='__main__':main()
