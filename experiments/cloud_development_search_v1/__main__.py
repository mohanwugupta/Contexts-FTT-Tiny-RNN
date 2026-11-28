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
args=parser.parse_args()
if args.action=="prepare":
    if not args.runtime or not args.numerical_image or not args.dependencies:
        parser.error("prepare requires --runtime and --numerical-image")
    result=prepare(args.out,args.runtime,args.numerical_image,args.dependencies)
elif args.action=="run":
    if not args.auth_file:parser.error("run requires --auth-file")
    result=run(args.out,args.auth_file,recover_authorized=args.recover_authorized)
else:
    from pathlib import Path
    root=Path(args.out)
    if args.action=="stop":
        (root/"STOP_REQUESTED").write_text("Owner requested stop\n")
        (root/"data/STOP_REQUESTED").write_text("Owner requested stop\n")
    result=json.loads((root/"state.json").read_text())
print(json.dumps(result,indent=2))
