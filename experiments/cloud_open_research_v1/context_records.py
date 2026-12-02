"""Freeze role inputs; tolerate only legacy untrusted history-preview rendering."""
import copy
from pathlib import Path
from research_search.common import read,write,clean,sha,fingerprint


def substantive(value):
 value=copy.deepcopy(clean(value));history=value.get('history') if isinstance(value,dict) else None
 if isinstance(history,dict):
  for entry in history.get('recent_rounds',[]):
   for result in entry.get('results',[]):
    for key in ['untrusted_claims_preview','untrusted_error_preview']:
     if isinstance(result.get(key),str):result.pop(key,None)
 return value


def freeze(root,number,role,context):
 root=Path(root);path=root/'open_rounds'/str(number)/(role+'-INPUT.json');context=clean(context)
 request=root/'calls'/('round-%02d-%s-request.json'%(number,role))
 if path.exists():saved=read(path)['context']
 elif request.exists():
  original=read(request)
  if original['role']!=role:raise ValueError('Saved role identity changed')
  saved=original['context']
 else:saved=context
 if saved!=context:
  if substantive(saved)!=substantive(context):raise ValueError('Saved scientific role context changed')
  repair=dict(kind='legacy-history-preview-order-only',original_context_sha256=fingerprint(saved),rebuilt_context_sha256=fingerprint(context),scientific_fields_unchanged=True)
  record=path.with_name(role+'-PRESENTATION_RECOVERY.json')
  if not record.exists():write(record,repair,True)
 value=dict(context=saved,source_request_sha256=sha(request) if request.exists() else None)
 if not path.exists():write(path,value,True)
 return saved
