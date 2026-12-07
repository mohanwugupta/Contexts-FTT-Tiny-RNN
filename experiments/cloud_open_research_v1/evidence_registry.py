"""Register exact in-scope delivered packets; no content adjudication or execution."""
from pathlib import Path
from . import records
from .contract import digest
from research_search.common import identifier,sha
VERSION='deterministic-analysis-v1'

def enabled(root):
 import json
 path=Path(root)/'definition.json'
 return path.exists() and json.loads(path.read_text()).get('deterministic_analysis_version')==VERSION

def entries(root,qid):
 identifier(qid);root=Path(root).resolve();found={}
 for p in sorted((root/'research_records/analysis_owner_v1'/qid/'artifacts/deliveries').glob('*.json')):
  if not p.resolve().is_relative_to(root):raise ValueError('Escaped delivered evidence')
  obj=records.unseal(p)
  if obj['question_id']!=qid:raise ValueError('Delivered evidence scope differs')
  message=obj['message'];mid=message['id'];identity=digest(message)
  if mid in found and found[mid]['source_identity']!=identity:raise ValueError('Delivered evidence identity changed')
  found[mid]=dict(id=mid,source_identity=identity,origin='delivered_scientific_packet',question_id=qid,
      retained_source=str(p.relative_to(root)),retained_sha256=sha(p),data=dict(notice='Exact in-scope delivered packet; its coverage is not inferred. Retrieve message through retained source/hash.',message_id=mid))
 return list(found.values())

def register(root,owner,messages):
 from .prompt_organization import identities
 qid=owner['id'];identifier(qid);wanted={qid,owner.get('parent')}|set(owner.get('related_job_ids',[]));known={x['id']:x['source_identity'] for x in entries(root,qid)}
 for message in messages:
  structured=message.get('structured_evidence');mid=message.get('id')
  if not isinstance(mid,str) or structured is None:continue
  if not (identities(structured)&wanted or message.get('question_id')==qid or message.get('target')==qid):continue
  identity=digest(message)
  if mid in known and known[mid]!=identity:raise ValueError('Delivered evidence identity changed')
  records.seal(Path(root)/'research_records/analysis_owner_v1'/qid/'artifacts/deliveries'/(identity+'.json'),dict(question_id=qid,message=message))
  known[mid]=identity
 return entries(root,qid)
