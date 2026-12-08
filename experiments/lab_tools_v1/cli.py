"""JSON command interface; no agent orchestration or implicit run creation."""
import argparse,json,sys,sqlite3
from jsonschema import ValidationError
from pathlib import Path
from . import api

def main(argv=None):
 p=argparse.ArgumentParser(prog='lab',description='Repeatable experimental tools under the existing coding-agent harness')
 sub=p.add_subparsers(dest='command',required=True)
 for name in ['status','logs','results','verify','report','compare','run']:
  a=sub.add_parser(name);a.add_argument('--run',required=True)
  if name in ['logs','results','verify']:a.add_argument('job')
  if name in ['results','report']:a.add_argument('--out',required=name=='report')
  if name=='logs':a.add_argument('--live',action='store_true');a.add_argument('--follow',action='store_true');a.add_argument('--duration',type=float,default=30);a.add_argument('--offset',type=int,default=0);a.add_argument('--length',type=int,default=64000)
  if name=='report':a.add_argument('--job',action='append',dest='jobs')
  if name=='status':a.add_argument('--job')
  if name=='compare':
   a.add_argument('left_job');a.add_argument('right_job');a.add_argument('--right-run');a.add_argument('--keys',required=True);a.add_argument('--out')
  if name=='run':a.add_argument('experiment');a.add_argument('--dry-run',action='store_true')
 a=sub.add_parser('behavior-query');a.add_argument('--run',required=True);a.add_argument('--request-json',required=True);a.add_argument('--out',required=True)
 a=sub.add_parser('rehearse');a.add_argument('--out',required=True);a.add_argument('--runtime-from',help='Optional existing prepared run: execute a CPU-only no-training sandbox fixture with its pinned numerical image')
 a=sub.add_parser('reference');a.add_argument('--out',required=True);a.add_argument('--runtime-from',required=True);a.add_argument('--program',default='srn_context_gradient_v1')
 for name in ['inspect','cancel','wait']:
  a=sub.add_parser(name);a.add_argument('--run',required=True);a.add_argument('job')
  if name=='cancel':a.add_argument('--reason',required=True)
  if name=='wait':a.add_argument('--timeout',type=float,default=30)
 a=sub.add_parser('operations-rehearsal');a.add_argument('--out',required=True);a.add_argument('--runtime-from',required=True)
 a=sub.add_parser('rescore');a.add_argument('--run',required=True);a.add_argument('job');a.add_argument('--out',required=True);a.add_argument('--evaluation');a.add_argument('--version',default='development-rescore-v1')
 a=sub.add_parser('benchmark-replay');a.add_argument('--run',required=True);a.add_argument('--out',required=True)
 a=sub.add_parser('revision');a.add_argument('--run',required=True);a.add_argument('before');a.add_argument('after');a.add_argument('--keys',required=True);a.add_argument('--out',required=True)
 a=sub.add_parser('design');a.add_argument('spec')
 a=sub.add_parser('decisions');a.add_argument('--run',required=True);a.add_argument('--out',required=True)
 a=sub.add_parser('pattern-report',aliases=['human-report']);a.add_argument('--run',required=True);a.add_argument('--job',action='append',required=True,dest='jobs');a.add_argument('--human');a.add_argument('--out',required=True)
 a=sub.add_parser('efficiency');a.add_argument('--run',required=True);a.add_argument('--adjudications');a.add_argument('--out',required=True)
 for name in ['saved-compare','behavior-summary','assay-summary','evidence-locate']:
  a=sub.add_parser(name);a.add_argument('--run',required=True);a.add_argument('--out',required=True)
  if name=='saved-compare':
   a.add_argument('--left-job',required=True);a.add_argument('--right-job',required=True);a.add_argument('--keys',default='configuration,seed,condition');a.add_argument('--checkpoints',action='store_true')
  else:a.add_argument('--job',required=True)
  if name in ['assay-summary','behavior-summary']:a.add_argument('--comparison-json',help='Explicit comparison-v1 JSON object')
  if name=='evidence-locate':a.add_argument('--field',required=True)
 a=sub.add_parser('question-replay');a.add_argument('--bundle',required=True);a.add_argument('--out',required=True)
 a=sub.add_parser('tool-help');a.add_argument('topic',nargs='?',default='index');a.add_argument('--run')
 a=sub.add_parser('manage',help='Explicit clean-catalogue lifecycle or read-only health projection');a.add_argument('action',choices=['prepare','validate','launch','health']);a.add_argument('--spec');a.add_argument('--run');a.add_argument('--state');a.add_argument('--current',help='Owner-maintained current-run pointer, health only')
 args=p.parse_args(argv)
 try:
  if args.command=='manage':
   if args.current and args.action!='health':raise ValueError('--current is health-only')
   from experiments.cloud_open_research_v1 import control
   if args.action=='prepare':
    if not args.spec:raise ValueError('--spec required')
    value=control.prepare(args.spec)
   elif args.action=='health' and args.current:
    if not args.state or args.run:raise ValueError('--state required and --run cannot accompany --current')
    value=control.health_current(args.current,args.state)
   else:
    if not args.run:raise ValueError('--run required')
    if args.action=='health':
     if not args.state:raise ValueError('--state required outside scientific run')
     value=control.health(args.run,args.state)
    else:value=getattr(control,args.action)(args.run)
  elif args.command=='question-replay':
   from .question_benchmark import replay
   value=replay(args.bundle,args.out)
  elif args.command=='tool-help':
   from experiments.cloud_open_research_v1.tool_registry import help_for
   value=help_for(args.topic,args.run)
  elif args.command=='behavior-query':
   from .saved_analysis import execute,compact,export_result
   full=execute(args.run,args.command,json.loads(args.request_json))
   value=dict(summary=compact(full),exports=export_result(args.run,full,args.out))
  elif args.command in ['saved-compare','behavior-summary','assay-summary','evidence-locate']:
   from .saved_analysis import execute,compact,export_result
   payload=dict(left_job=args.left_job,right_job=args.right_job,keys=args.keys.split(','),checkpoints=args.checkpoints) if args.command=='saved-compare' else dict(job_id=args.job,field=getattr(args,'field',None))
   if getattr(args,'comparison_json',None):payload['comparison']=json.loads(args.comparison_json)
   full=execute(args.run,args.command,payload)
   value=dict(summary=compact(full),exports=export_result(args.run,full,args.out))
  elif args.command=='efficiency':
   from .efficiency import report
   value=report(args.run,args.adjudications)
   folder=api.output_directory(args.out,[args.run])
   value=dict(report=value,export=api.export(folder/'efficiency.json',value))
  elif args.command in ['inspect','cancel','wait']:
   from . import operations
   if args.command=='inspect':value=operations.inspect(args.run,args.job)
   elif args.command=='cancel':value=operations.cancel(args.run,args.job,args.reason)
   else:value=operations.wait(args.run,args.job,args.timeout)
  elif args.command=='operations-rehearsal':
   from .job_operations_rehearsal import rehearse
   value=rehearse(args.out,args.runtime_from)
  elif args.command=='rescore':
   from .rescore import rescore
   value=rescore(args.run,args.job,args.out,evaluation=args.evaluation,version=args.version)
  elif args.command=='benchmark-replay':
   from .benchmark_replay import replay
   value=replay(args.run,args.out)
  elif args.command=='revision':
   from .science import revision
   value=revision(args.run,args.before,args.after,args.keys.split(','),args.out)
  elif args.command=='design':
   from .science import design
   value=design(json.loads(Path(args.spec).read_text()))
  elif args.command=='decisions':
   from .science import export
   value=export(args.run,args.out)
  elif args.command in ['pattern-report','human-report']:
   from .human_comparison import report
   value=report(args.run,args.jobs,args.out,args.human)
  elif args.command=='status':value=api.job(args.run,args.job) if args.job else api.status(args.run)
  elif args.command=='logs':
   if args.follow:
    from .operations import follow
    for frame in follow(args.run,args.job,args.duration,length=args.length):print(json.dumps(dict(schema='lab-command-v1',command='logs',ok=True,result=frame),allow_nan=False),flush=True)
    return 0
   if args.live:
    from .operations import logs
    value=logs(args.run,args.job,args.offset,args.length)
   else:value=api.logs(args.run,args.job,args.offset,args.length)
  elif args.command=='results':value=api.results(args.run,args.job,args.out)
  elif args.command=='verify':value=api.verify(args.run,args.job)
  elif args.command=='report':
   jobs=args.jobs
   if jobs is None:
    with api.database(args.run) as db:jobs=[r[0] for r in db.execute("select id from open_jobs where mode!='evaluate' order by rowid")]
   value=api.report(args.run,jobs,args.out)
  elif args.command=='compare':
   value=api.compare(args.run,args.left_job,args.right_run or args.run,args.right_job,keys=args.keys.split(','))
   if args.out:value=dict(comparison=value,export=api.export(api.output_directory(args.out,[args.run,args.right_run or args.run])/'comparison.json',value))
  elif args.command=='run':value=api.run(args.run,json.loads(Path(args.experiment).read_text()),dry_run=args.dry_run)
  elif args.command=='reference':
   from .reference_experiment import reference_experiment
   value=reference_experiment(args.out,runtime_from=args.runtime_from,program_id=args.program)
  else:
   from .rehearsal import rehearse
   value=rehearse(args.out,runtime_from=args.runtime_from)
  print(json.dumps(dict(schema='lab-command-v1',command=args.command,ok=True,result=value),allow_nan=False));return 0
 except (ValueError,OSError,RuntimeError,KeyError,TypeError,ValidationError,sqlite3.Error) as error:
  print(json.dumps(dict(schema='lab-command-v1',command=args.command,ok=False,error=dict(type=type(error).__name__,message=str(error)))));return 1
if __name__=='__main__':raise SystemExit(main())
