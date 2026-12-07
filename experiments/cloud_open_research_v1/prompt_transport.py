"""Lossless retained JSON paging and adaptation to the observed service input limit."""
import copy,json
from pathlib import Path
from research_search.common import sha
from . import records
from .contract import digest
HARD_CHARACTERS=1048576
PAGE_CHARACTERS=48000
PREFERRED_PROMPT_CHARACTERS=4*PAGE_CHARACTERS

def encoded(value):return json.dumps(value,ensure_ascii=False,separators=(',',':'))
def characters(text):return len(text.encode('utf-16-le'))//2

def fragments(value,path=()):
 if characters(encoded(value))<=PAGE_CHARACTERS:
  yield dict(json_path=list(path),value=value);return
 if isinstance(value,dict):
  for key,v in value.items():yield from fragments(v,(*path,key))
 elif isinstance(value,list):
  def chunks(items,start):
   if characters(encoded(items))<=PAGE_CHARACTERS:
    yield dict(json_path=list(path),array_offset=start,value=items)
   elif len(items)>1:
    mid=len(items)//2;yield from chunks(items[:mid],start);yield from chunks(items[mid:],start+mid)
   elif items:yield from fragments(items[0],(*path,start))
  yield from chunks(value,0)
 elif isinstance(value,str):
  # Size is chosen from actual serialized text, preserving escape/unicode expansion.
  start=0
  while start<len(value):
   end=min(len(value),start+PAGE_CHARACTERS//8)
   yield dict(json_path=list(path),text_offset=start,value=value[start:end]);start=end
 else:yield dict(json_path=list(path),value=value)

def page(value,source,identity,json_path=(),offset=0):
 parts=list(fragments(value));offset=int(offset)
 if not 0<=offset<=len(parts):raise ValueError('Invalid retained fragment offset')
 selected=[];stop=offset
 while stop<len(parts):
  if selected and characters(encoded(selected+[parts[stop]]))>PAGE_CHARACTERS:break
  selected.append(parts[stop]);stop+=1
 payload=dict(source=source,sha256=identity,json_path=list(json_path),offset=stop)
 return dict(representation='lossless-json-fragments-v1',content=selected,complete=offset==0 and stop==len(parts),fragment_offset=offset,total_fragments=len(parts),next_fragment_offset=stop if stop<len(parts) else None,retained_source=source,retained_sha256=identity,selected_json_path=list(json_path),next_command=dict(kind='retained',payload_json=encoded(payload)) if stop<len(parts) else None,coverage='Exact fragment values and typed JSON paths; full selected object retained. Reconstruct arrays with array_offset and strings with text_offset. Completeness refers to selected JSON, not scientific validity.')

def load_page(root,payload):
 root=Path(root).resolve();p=root/payload['source'];relative=p.relative_to(root).parts
 if p.is_symlink() or not p.resolve().is_relative_to(root) or relative[:2] not in [('research_records','prompt_transport_v1'),('research_records','analysis_owner_v1')]:raise ValueError('Unavailable retained analysis source')
 if relative[:2]==('research_records','analysis_owner_v1') and (len(relative)<4 or relative[3]!='artifacts'):raise ValueError('Only retained artifact values are readable')
 if sha(p)!=payload['sha256']:raise ValueError('Retained source changed')
 value=records.unseal(p);route=payload.get('json_path',[])
 try:
  for key in route:value=value[key]
 except (KeyError,IndexError,TypeError) as e:raise ValueError('Unavailable retained JSON section') from e
 return page(value,payload['source'],payload['sha256'],route,payload.get('offset',0))

def assemble(root,label,task,role,context,guidance):
 if getattr(task,'prompt_organization','legacy-v1')=='focused-v1':
  from .prompt_organization import prepare
  context,guidance=prepare(root,label,task,role,context,guidance)
 prompt=task.prompt(role,context,guidance)
 if characters(prompt)<=PREFERRED_PROMPT_CHARACTERS:return prompt
 root=Path(root);full=dict(context=context,owner_messages=guidance);record=root/'research_records/prompt_transport_v1'/(label+'-'+digest(full)+'.json');records.seal(record,full)
 source=str(record.relative_to(root));identity=sha(record);working=copy.deepcopy(full)
 def candidates(v,path=()):
  if isinstance(v,dict):
   for k,x in v.items():
    if len(path)>=1 and characters(encoded(x))>PAGE_CHARACTERS and not (isinstance(x,dict) and x.get('representation')=='lossless-json-fragments-v1'):yield (characters(encoded(x)),(*path,k),x)
    # Preserve outer context topology when choosing the largest descendant.
    if characters(encoded(x))>PAGE_CHARACTERS and not (isinstance(x,dict) and x.get('representation')=='lossless-json-fragments-v1'):yield from candidates(x,(*path,k))
  elif isinstance(v,list):
   for i,x in enumerate(v):
    if characters(encoded(x))>PAGE_CHARACTERS:
     yield (characters(encoded(x)),(*path,i),x)
     yield from candidates(x,(*path,i))
 while characters(prompt)>PREFERRED_PROMPT_CHARACTERS:
  options=list(candidates(working))
  if getattr(task,'prompt_organization','legacy-v1')=='focused-v1':
   # PI transport acknowledgements require the exact frozen message object.
   # Owner-authored instructions also remain inline, regardless of role.
   def mutable(path):
    if not path or path[0]!='owner_messages':return True
    if role=='open_pi' or len(path)<2:return False
    index=path[1]
    return isinstance(index,int) and str(working['owner_messages'][index].get('id','')).startswith('evtbl-')
   options=[item for item in options if mutable(item[1])]
  if not options:
   # Fixed task text is pinned and small; retain both dynamic roots as pages.
   options=[(characters(encoded(working['context'])),('context',),working['context'])]
  size,path,value=max(options,key=lambda x:(len(x[1]),x[0]));parent=working
  for key in path[:-1]:parent=parent[key]
  replacement=page(value,source,identity,path)
  parent[path[-1]]=replacement
  # Keep the short pinned reasoning cue visible even when the whole context
  # becomes a retained page. The complete original remains in the archive.
  if context.get('scientific_reasoning') is not None:
   working['context']['scientific_reasoning']=context['scientific_reasoning']
  new=task.prompt(role,working['context'],working['owner_messages'])
  if characters(new)>=characters(prompt):
   if characters(prompt)<=HARD_CHARACTERS:break
   raise ValueError('Pinned task alone exceeds service input capacity')
  prompt=new
 audit=root/'research_records/prompt_transport_v1'/(label+'-ADAPTATION.json')
 records.seal(audit,dict(full_source=source,sha256=identity,original_characters=characters(task.prompt(role,context,guidance)),submitted_characters=characters(prompt),hard_characters=HARD_CHARACTERS,scientific_values_retained=True))
 return prompt
