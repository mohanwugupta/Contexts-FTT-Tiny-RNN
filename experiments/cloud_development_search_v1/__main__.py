import argparse
import json
from .controller import prepare, run

parser=argparse.ArgumentParser()
parser.add_argument("action",choices=["prepare","run","status","stop"])
parser.add_argument("--out",required=True)
parser.add_argument("--runtime")
parser.add_argument("--numerical-image")
parser.add_argument("--auth-file")
parser.add_argument("--dependencies")
parser.add_argument("--recover-authorized",action="store_true")
parser.add_argument("--workflow",choices=["open","deliberation","legacy"],default="open")
parser.add_argument("--proposal-pool-size",type=int,choices=[2,4],default=4)
parser.add_argument("--numerical-workers",type=int,choices=[1,2,4],default=4)
parser.add_argument("--budget-from")
parser.add_argument("--duration-hours",type=int,choices=[48,72],default=48)
parser.add_argument("--weekly-limit",type=int,choices=[50])
parser.add_argument("--round-cap",type=int,choices=[300,1000],default=300)
args=parser.parse_args()
if args.action=="prepare":
    if not args.runtime or not args.numerical_image or not args.dependencies:
        parser.error("prepare requires --runtime and --numerical-image")
    if args.workflow=="open":
        from experiments.cloud_open_research_v1.manager import prepare as open_prepare
        result=open_prepare(args.out,args.runtime,args.numerical_image,args.dependencies,workers=args.numerical_workers,budget_from=args.budget_from,wall_hours=args.duration_hours,weekly_limit=args.weekly_limit,round_cap=args.round_cap)
    else:result=prepare(args.out,args.runtime,args.numerical_image,args.dependencies,workflow=args.workflow,proposal_pool_size=args.proposal_pool_size,numerical_workers=args.numerical_workers)
elif args.action=="run":
    if not args.auth_file:parser.error("run requires --auth-file")
    from pathlib import Path
    definition=json.loads((Path(args.out)/"definition.json").read_text())
    if definition.get("experiment_protocol")=="open-research-v1":
        if args.recover_authorized:parser.error("Open execution does not migrate old campaigns")
        from experiments.cloud_open_research_v1.manager import run as open_run
        result=open_run(args.out,args.auth_file)
    else:result=run(args.out,args.auth_file,recover_authorized=args.recover_authorized)
else:
    from pathlib import Path
    root=Path(args.out)
    if args.action=="stop":
        (root/"STOP_REQUESTED").write_text("Owner requested stop\n")
        (root/"data/STOP_REQUESTED").write_text("Owner requested stop\n")
    result=json.loads((root/"state.json").read_text())
print(json.dumps(result,indent=2))
