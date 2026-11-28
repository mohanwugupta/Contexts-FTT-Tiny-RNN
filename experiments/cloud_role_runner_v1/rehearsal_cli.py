"""Prepare/request/call/compute/status/stop for the fresh cached rehearsal."""
import argparse,json
from pathlib import Path
from . import rehearsal as r

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('action',choices=['prepare','request','call','compute','status','stop']);p.add_argument('--out',required=True,type=Path);p.add_argument('--runtime',type=Path);p.add_argument('--evidence',type=Path);p.add_argument('--approval');p.add_argument('--auth-file',type=Path);a=p.parse_args()
 if a.action=='prepare':
  if not a.runtime or not a.evidence:p.error('prepare requires runtime and pinned public evidence directory')
  result=r.prepare(a.out,json.loads(a.runtime.read_text()),a.evidence)
 else:
  s=r.open_store(a.out)
  try:
   if a.action in ['request','call']:
    if not a.runtime:p.error('runtime required')
    rt=json.loads(a.runtime.read_text())
    if a.action=='call' and not a.approval:p.error('exact approval SHA required; no call started')
    result=r.request(s,rt) if a.action=='request' else r.call(s,rt,a.approval,a.auth_file)
   elif a.action=='compute':result=r.compute(s)
   elif a.action=='stop':s.control('stopped');result=r.status(s)
   else:result=r.status(s)
  finally:s.close()
 print(json.dumps(result,indent=2));return 0 if result.get('passed',True) else 3
if __name__=='__main__':raise SystemExit(main())
