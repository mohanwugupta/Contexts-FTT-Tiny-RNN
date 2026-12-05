"""Hash-verified, retained artifact pages for the analysis owner; no execution."""
import json
from pathlib import Path
from research_search.common import read,sha
from . import records
from .contract import digest

SOFT_PAGE_BYTES=48000

def retrieve(root,state,payload):
 from .engine import artifacts
 root=Path(root).resolve();folder=artifacts(root,payload['job_id']);name=payload['artifact'];path=folder/name
 if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()) or not path.is_file():raise ValueError('Unavailable artifact')
 manifest=read(folder.parent/'ARTIFACTS.json')
 if name not in manifest or sha(path)!=manifest[name]:raise ValueError('Artifact hash mismatch')
 if path.suffix.lower()!='.json':
  from .evidence import artifact_view
  value,identity=artifact_view(folder,name,payload)
  return dict(data=value,source_identity=identity)
 route=payload.get('json_path',[])
 if not isinstance(route,list) or any(type(k) not in [str,int] for k in route):raise ValueError('Explicit JSON keys/indices required')
 value=read(path)
 try:
  for key in route:value=value[key]
 except (KeyError,IndexError,TypeError) as error:raise ValueError('Unavailable JSON section') from error
 identity=digest(dict(artifact_sha256=manifest[name],json_path=route))
 retained=root/'research_records/analysis_owner_v1'/state['id']/'artifacts'/(identity+'.json')
 records.seal(retained,dict(source_identity=identity,artifact=name,artifact_sha256=manifest[name],json_path=route,value=value))
 offset=payload.get('offset',0);limit=payload.get('limit')
 if type(offset) is not int or offset<0 or limit is not None and (type(limit) is not int or limit<=0):raise ValueError('Positive page size and nonnegative offset required')
 next_command=None
 large_nested=(isinstance(value,(dict,str)) and len(json.dumps(value,ensure_ascii=False))>SOFT_PAGE_BYTES) or (isinstance(value,list) and any(len(json.dumps(x,ensure_ascii=False))>SOFT_PAGE_BYTES for x in value))
 if large_nested:
  from .prompt_transport import page as fragment_page
  data=fragment_page(value,str(retained.relative_to(root)),sha(retained),['value'])
  data.update(artifact=name,sha256=manifest[name],soft_target_exceeded=False)
  return dict(data=data,source_identity=identity,retained_source=str(retained.relative_to(root)),retained_sha256=sha(retained))
 if isinstance(value,list):
  if offset>len(value):raise ValueError('Offset exceeds saved array')
  end=min(len(value),offset+(limit if limit is not None else len(value)));stop=offset;size=0
  while stop<end:
   item_size=len(json.dumps(value[stop],ensure_ascii=False,separators=(',',':')).encode())
   if stop>offset and size+item_size>SOFT_PAGE_BYTES:break
   size+=item_size;stop+=1
  content=value[offset:stop]
  # Cursor covers every remaining row, including a requested partial slice.
  if stop<len(value):
   following=dict(payload,offset=stop)
   if limit is not None:following['limit']=max(1,end-stop) if stop<end else limit
   next_command=dict(kind='artifact',payload_json=json.dumps(following,separators=(',',':')))
  page=dict(json_path=route,offset=offset,total_items=len(value),returned_items=stop-offset,next_offset=stop if stop<len(value) else None)
  complete=offset==0 and stop==len(value)
 else:
  content=value;size=len(json.dumps(value,ensure_ascii=False,separators=(',',':')).encode());page=dict(json_path=route,offset=0,total_items=None,returned_items=None,next_offset=None);complete=True
 data=dict(artifact=name,sha256=manifest[name],content=content,page=page,complete=complete,requested_page_complete=not isinstance(value,list) or stop==end,soft_target_exceeded=size>SOFT_PAGE_BYTES,next_command=next_command,coverage='Exact returned values; full selected JSON retained. A later page is not the whole dataset.')
 return dict(data=data,source_identity=identity,retained_source=str(retained.relative_to(root)),retained_sha256=sha(retained))
