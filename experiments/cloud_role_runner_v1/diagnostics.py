"""One offline error/CLI-compatibility report. No auth read, ledger or provider."""
import json,os,re,resource,subprocess,tempfile,time
from pathlib import Path
from .agent import guard_campaign
from .contract import codex_argv,save,sha

def scrub(text):
 text=re.sub(r'\beyJ[A-Za-z0-9_-]*\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b','[REDACTED_JWT]',text)
 return re.sub(r'\bsk-[A-Za-z0-9_-]{16,}\b','[REDACTED_KEY]',text)

def inspect_failure(attempt):
 attempt=Path(attempt);p=attempt/'stage/output';err=p/'stderr.log';process=p/'PROCESS.json';receipt=attempt/'RECEIPT.json'
 stderr=scrub(err.read_text(errors='replace')[:8192]) if err.is_file() else None
 text=(stderr or '').lower();category='undetermined'
 if 'unexpected argument' in text or 'unrecognized' in text:category='cli_arguments'
 elif 'read-only file system' in text or 'permission denied writing' in text:category='application_state_permission'
 elif 'operation not permitted' in text or 'permission denied' in text:category='process_or_filesystem_permission'
 elif 'certificate' in text or 'unknown issuer' in text:category='tls'
 elif 'unauthorized' in text or 'invalid_grant' in text:category='authentication'
 raw=json.loads(process.read_text()) if process.is_file() else None
 safe=None if raw is None else {k:raw.get(k) for k in ['returncode','CLI_returncode','timed_out','CPU_seconds','wall_seconds','protocol_error','preflight_stage'] if k in raw}
 return dict(category=category,stderr_excerpt=stderr,process=safe,receipt=json.loads(receipt.read_text()) if receipt.is_file() else None,missing_files=[str(x.relative_to(attempt)) for x in [err,process,receipt] if not x.is_file()],interpretation='Pattern classification only; retain original cause and missing data')

def diagnose(runtime,attempt,out):
 out=Path(out).absolute();guard_campaign(out)
 if out.exists() or out.is_symlink() or any(p.is_symlink() for p in out.parents):raise ValueError('New private diagnostic output required')
 binary=Path(runtime['codex_path'])
 if sha(binary)!=runtime['codex_sha256']:raise ValueError('Pinned installed CLI changed; no download or fallback')
 start=time.monotonic();cpu=time.process_time();before=resource.getrusage(resource.RUSAGE_CHILDREN);checks=[]
 failure=inspect_failure(attempt)
 with tempfile.TemporaryDirectory(prefix='srn-offline-cli-help-') as td:
  env={k:os.environ[k] for k in ['PATH','LANG','SYSTEMROOT'] if k in os.environ};env.update(HOME=td,CODEX_HOME=td)
  commands=[('version',[str(binary),'--version'])]
  for mode in ['login','quota','exec']:
   args=codex_argv(mode);args[0]=str(binary)
   if args[-1]=='-':args=args[:-1]
   commands.append((mode,args+['--help']))
  for mode,args in commands:
   began=time.monotonic()
   try:
    result=subprocess.run(args,env=env,text=True,capture_output=True,timeout=15,close_fds=True)
    checks.append(dict(mode=mode,returncode=result.returncode,timed_out=False,stdout=scrub(result.stdout[:8192]),stderr=scrub(result.stderr[:8192]),wall_seconds=time.monotonic()-began))
   except subprocess.TimeoutExpired:checks.append(dict(mode=mode,returncode=None,timed_out=True,wall_seconds=time.monotonic()-began))
 after=resource.getrusage(resource.RUSAGE_CHILDREN)
 result=dict(offline=True,saved_failure=failure,CLI_sha256=runtime['codex_sha256'],compatibility_checks=checks,compatibility_passed=all(x['returncode']==0 and not x['timed_out'] for x in checks),new_provider_calls=0,new_model_calls=0,new_optimizer_steps=0,ledger_opened=False,wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu+after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,next='Review complete diagnostic; no retry or new campaign authorized')
 out.mkdir(parents=True,mode=0o700);save(out/'DIAGNOSIS.json',result);return result
