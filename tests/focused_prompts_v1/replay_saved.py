"""Offline prompt replay. Never launches a role, worker or study."""
import argparse,hashlib,json,re,time
from pathlib import Path
from dataclasses import replace
from experiments.cloud_open_research_v1 import records
from experiments.cloud_open_research_v1.tasks import Task
from experiments.cloud_open_research_v1.prompt_transport import assemble


def replay(run,out,labels):
 root=Path(run).resolve();out=Path(out).resolve()
 if out.is_relative_to(root):raise ValueError('Replay output must be outside scientific run')
 out.mkdir(parents=True,exist_ok=True);definition=json.loads((root/'definition.json').read_text());task=replace(Task.load(root,definition['task_manifest']),prompt_organization='focused-v1');results=[];started=time.process_time()
 for label in labels:
  if not re.fullmatch(r'round-[0-9]+-[A-Za-z0-9_-]+',label):raise ValueError('Explicit saved role label required')
  role=label.split('-',2)[2];request=json.loads((root/'requests'/(label+'.json')).read_text());original=request['prompt']
  if request['prompt_sha256']!=hashlib.sha256(original.encode()).hexdigest():raise ValueError('Saved prompt hash changed')
  adaptation=root/'research_records/prompt_transport_v1'/(label+'-ADAPTATION.json')
  if adaptation.exists():
   a=records.unseal(adaptation);source=(root/a['full_source']).resolve()
   if not source.is_relative_to(root/'research_records/prompt_transport_v1'):raise ValueError('Unsafe archived context')
   full=records.unseal(source);context=full['context'];packet=full['owner_messages'];origin='exact retained pre-transport context'
  else:
   context=json.loads(original.split('\nCONTEXT ',1)[1]);packet=json.JSONDecoder().raw_decode(original.split('OWNER MESSAGES ',1)[1])[0];origin='exact archived application prompt context'
  target=out/role;target.mkdir(exist_ok=True);prompt=assemble(target,label,task,role,context,packet);(target/'FOCUSED_PROMPT.txt').write_text(prompt)
  audit=records.unseal(target/'research_records/prompt_transport_v1'/(label+'-ORGANIZATION.json'))
  actual=json.JSONDecoder().raw_decode(prompt.split('OWNER MESSAGES ',1)[1])[0]
  results.append(dict(role=role,input_source=origin,original_submitted_characters=len(original),focused_submitted_characters=len(prompt),reduction_percent=100*(1-len(prompt)/len(original)),selected_message_ids=audit['selected_message_ids'],deferred_message_ids=audit['deferred_message_ids'],PI_packet_unchanged=actual==packet if role=='open_pi' else None,full_retained_source=audit['source']))
 record=dict(CPU_seconds=time.process_time()-started,CPU_measurement='process_time for offline synchronous prompt assembly',source_root=str(root),models_called=0,numerical_jobs=0,prompt_replay_only=True,active_run_unchanged=True,results=results)
 (out/'REHEARSAL.json').write_text(json.dumps(record,indent=2)+'\n');return record

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);p.add_argument('--label',action='append',required=True);a=p.parse_args();print(json.dumps(replay(a.run,a.out,a.label),indent=2))
