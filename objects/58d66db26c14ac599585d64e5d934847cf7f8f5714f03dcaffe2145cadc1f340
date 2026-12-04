"""A reconciled, isolated model reply survives a later quota-read interruption."""
import json,time,uuid
from pathlib import Path
from research_search.common import read,write,sha,clean,fingerprint
from research_search.orchestration.budget import usage


def _paths(root,label):
 return dict(request=Path(root)/'calls'/(label+'-request.json'),reply=Path(root)/'replies'/(label+'.json'),receipt=Path(root)/'calls'/(label+'-exec')/'RECEIPT.json')


def _verify(root,store,label,role,context,schema,call_id,cpu_id):
 import jsonschema
 paths=_paths(root,label);request=read(paths['request']);reply=read(paths['reply']);receipt=read(paths['receipt'])
 if request['role']!=role or request['context']!=clean(context) or request['schema']!=schema:raise RuntimeError('Pending role input/schema differs')
 if (receipt.get('passed') is not True or receipt.get('resources_removed') is not True
     or receipt.get('effective_configuration_verified') is not True or receipt.get('isolation',{}).get('passed') is not True
     or receipt.get('timed_out') is True or receipt.get('cancelled') is True):raise RuntimeError('Pending role containment proof incomplete')
 call=store.db.execute('SELECT * FROM calls WHERE id=?',(call_id,)).fetchone();cpu=store.db.execute('SELECT * FROM cpu WHERE id=?',(cpu_id,)).fetchone()
 if not call or call['status']!='reconciled' or not call['raw'] or not cpu or cpu['status']!='reconciled':raise RuntimeError('Pending role usage/CPU unresolved')
 actual=json.loads(call['raw']);total,cached=usage(actual)
 if total!=call['total'] or cached!=call['cached']:raise RuntimeError('Pending role usage differs')
 jsonschema.validate(reply,schema)
 return paths,reply,actual,request


def capture(root,store,label,role,context,schema,call_id,cpu_id,definition,*,legacy_recovery=False):
 paths,reply,actual,request=_verify(root,store,label,role,context,schema,call_id,cpu_id)
 value=dict(version='role-ready-v1',at=time.time(),label=label,role=role,call_id=call_id,cpu_id=cpu_id,usage=actual,
  hashes={key:sha(path) for key,path in paths.items()},context_sha256=fingerprint(clean(context)),schema_sha256=fingerprint(schema),
  model=definition.get('new_role_model'),thinking=definition.get('new_role_thinking'),message_ids=request.get('message_ids',[]),legacy_recovery=legacy_recovery)
 path=Path(root)/'calls'/(label+'-READY.json')
 if path.exists():
  existing=read(path)
  if {k:v for k,v in existing.items() if k!='at'}!={k:v for k,v in value.items() if k!='at'}:raise RuntimeError('Pending role identity changed')
  return existing
 write(path,value,True);return value


def resume(root,definition,store,runtime,auth_path,label,role,context,schema,deadline,*,quota_check,refresh_auth,event):
 path=Path(root)/'calls'/(label+'-READY.json')
 if not path.exists():return None
 saved=read(path)
 if saved.get('version')!='role-ready-v1' or saved['label']!=label or saved['role']!=role:raise RuntimeError('Pending role version/identity differs')
 paths,reply,actual,request=_verify(root,store,label,role,context,schema,saved['call_id'],saved['cpu_id'])
 if saved['hashes']!={key:sha(p) for key,p in paths.items()} or saved['usage']!=actual:raise RuntimeError('Pending role evidence changed')
 events=Path(root)/'events.jsonl'
 if events.exists():
  for line in events.read_text().splitlines():
   row=json.loads(line)
   if row.get('kind')=='role_completed' and row.get('value',{}).get('label')==label:return None
 auth=refresh_auth(auth_path,root,deadline)
 _,percent=quota_check(root,definition,store,runtime,auth,label+'-after-resume-'+uuid.uuid4().hex[:12],deadline)
 event(root,'role_completed',dict(label=label,call_id=saved['call_id'],cpu_id=saved['cpu_id'],usage=actual,weekly_before=None,weekly_after=percent,
  model=saved.get('model'),thinking=saved.get('thinking'),message_ids=saved.get('message_ids',[]),resumed_after_quota_interruption=True,new_model_call=False))
 if definition.get('communication_enabled') and reply.get('addressed_message_ids'):
  from .messaging import acknowledge_messages
  try:acknowledge_messages(root,label,reply['addressed_message_ids'],saved['call_id'])
  except ValueError as error:event(root,'message_ack_rejected',dict(label=label,call_id=saved['call_id'],reason=str(error),questions_remain_active=True))
 return reply
