"""Narrow owner acknowledgement of saved closed turn/start input-size rejection."""
import json,re
from pathlib import Path
from research_search.common import read,sha,identifier
from .contract import digest
from .recovery_state import classify
from .prompt_transport import HARD_CHARACTERS,characters

def inspect(root,label):
 identifier(label)
 root=Path(root).resolve();folder=root/'calls'/(label+'-exec');receipt=read(folder/'RECEIPT.json');failure=classify(receipt)
 stderr=(folder/'stage/output/stderr.log').read_text()
 match=re.search(r'"input_error_code"\s*:\s*"input_too_large".*?"max_chars"\s*:\s*(\d+).*?"actual_chars"\s*:\s*(\d+)',stderr)
 events=[json.loads(line) for line in (folder/'stage/output/events.jsonl').read_text().splitlines() if line.strip()]
 request=root/'requests'/(label+'.json')
 if not failure.closed or not failure.cpu_known or receipt.get('timed_out') or receipt.get('cancelled') or receipt.get('failure_stage')!='execution' or receipt.get('returncode')!=3 or not match or 'turn/start' not in stderr or '(code -32602)' not in stderr:raise ValueError('Exact closed CPU-metered input rejection required')
 maximum,actual=map(int,match.groups())
 if maximum!=HARD_CHARACTERS or actual<=maximum or characters(read(request)['prompt'])!=actual:raise ValueError('Input rejection does not match preserved request')
 if any(e.get('type')!='thread.started' for e in events):raise ValueError('Additional turn events require separate investigation')
 files=[folder/'RECEIPT.json',folder/'stage/output/PROCESS.json',folder/'stage/output/ISOLATION.json',folder/'stage/output/stderr.log',folder/'stage/output/events.jsonl',request]
 return dict(kind='closed-turn-start-input-too-large-v1',max_characters=maximum,actual_characters=actual,actual_model_usage=None,reservation_is_not_actual_spend=True,evidence_sha256={str(p.relative_to(root)):sha(p) for p in files})

def validate(root,definition,row):
 ref=(definition.get('input_rejection_acknowledgements') or {}).get(row['id'])
 if not ref:raise ValueError('Unacknowledged input rejection')
 root=Path(root).resolve();path=root/ref['file']
 if not path.resolve().is_relative_to(root) or path.is_symlink() or sha(path)!=ref['sha256']:raise ValueError('Input rejection acknowledgement changed')
 ack=read(path)
 if ack.get('user_authorized') is not True or not ack.get('user_instruction') or ack['call_row_sha256']!=digest(row) or ack['failure']!=inspect(root,row['id']):raise ValueError('Input rejection evidence or usage changed')
 return ack
