"""Positive pre-start lifecycle proof; never estimate usage after model startup."""
from pathlib import Path
from research_search.common import read


def verified(folder,receipt,commands):
 folder=Path(folder)
 if not (receipt.get('mode')=='exec' and receipt.get('failure_stage')=='setup'
  and receipt.get('error_type') in ['TimeoutExpired','TimeoutError']
  and receipt.get('resources_removed') is True and receipt.get('role_start_requested') is False
  and receipt.get('execution_wall_seconds')==0 and isinstance(commands,list) and commands):return False
 if any((folder/'stage/output'/name).exists() for name in ['events.jsonl','PROCESS.json','ISOLATION.json']):return False
 created=False
 for item in commands:
  command=item.get('command');phase=item.get('phase')
  if phase not in ['setup','cleanup'] or not isinstance(command,list) or not command:return False
  if Path(command[0]).name!='docker':return False
  tokens=command[1:]
  while tokens and tokens[0].startswith('--host='):tokens=tokens[1:]
  if not tokens:return False
  action=tokens[0]
  if phase=='setup':
   if action=='network' and len(tokens)>1 and tokens[1] in ['create','inspect']:continue
   if action!='create' or '--name' not in tokens:return False
   i=tokens.index('--name')+1
   if i>=len(tokens) or not tokens[i].endswith('-relay'):return False
   created=True
  elif action not in ['stop','rm'] and not (action=='network' and len(tokens)>1 and tokens[1]=='rm'):return False
 return created


def finish_closed(root,store,folder,result,label,call_id,cpu_id):
 """Return False unless proof is complete; otherwise retain CPU and skip role."""
 path=Path(folder)/'DOCKER_COMMANDS.json'
 if not path.exists() or not verified(folder,result,read(path)):return False
 from .controller import event,RecoverableRoleError
 zero=dict(input_tokens=0,cached_input_tokens=0,output_tokens=0)
 store.reconcile_call(call_id,zero)
 event(root,'role_pre_model_setup_closed',dict(label=label,call_id=call_id,cpu_id=cpu_id,usage=zero,receipt=str(Path(folder).relative_to(root)),resources_removed=True,new_model_call=False,unmeasured_cpu_reservation_retained=True,no_automatic_retry=True))
 raise RecoverableRoleError('Closed Docker setup timeout before role startup; zero model tokens proven, unmeasured CPU hold retained; failed attempt preserved without automatic retry at '+label)
