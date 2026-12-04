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
 primary=path
 if request.exists():
  original=read(request)
  if original['role']!=role:raise ValueError('Saved role identity changed')
  saved=original['context']
  if path.exists() and read(path)['context']!=saved:path=primary.with_name(role+'-INPUT-'+fingerprint(saved)+'.json')
 elif path.exists():
  saved=read(path)['context']
  attempt=root/'calls'/('round-%02d-%s-exec'%(number,role))
  if saved!=context and not attempt.exists():
   # An immutable context snapshot preceding a failed preflight is not a model
   # dispatch. Preserve it and append a version for newly available evidence.
   saved=context;path=primary.with_name(role+'-INPUT-'+fingerprint(saved)+'.json')
 else:saved=context
 if saved!=context:
  if substantive(saved)!=substantive(context):raise ValueError('Saved scientific role context changed')
  repair=dict(kind='legacy-history-preview-order-only',original_context_sha256=fingerprint(saved),rebuilt_context_sha256=fingerprint(context),scientific_fields_unchanged=True)
  record=path.with_name(role+'-PRESENTATION_RECOVERY.json')
  if not record.exists():write(record,repair,True)
 value=dict(context=saved,source_request_sha256=sha(request) if request.exists() else None,previous_input_sha256=sha(primary) if primary.exists() and path!=primary else None)
 if not path.exists():write(path,value,True)
 return saved
