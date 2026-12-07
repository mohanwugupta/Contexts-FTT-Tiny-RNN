"""Shared explicit saved-trial identity. Never infer identity from a trial label."""
import math
from .contract import digest
INDEX_FIELDS=('config_index','config_id','configuration_id','setting_index','configuration_index')
PARAMETER_FIELDS=('configuration','config','model_spec')

def normalize(item):
 indices={k:item[k] for k in INDEX_FIELDS if item.get(k) is not None}
 if item.get('configuration') is not None and not isinstance(item['configuration'],dict):indices['configuration']=item['configuration']
 issues=[]
 if any(type(v) not in (int,float,str,bool) or type(v) is float and not math.isfinite(v) for v in indices.values()):issues.append('non_scalar_index')
 elif len({digest(v) for v in indices.values()})>1:issues.append('conflicting_explicit_fields')
 parameters={k:item[k] for k in PARAMETER_FIELDS if isinstance(item.get(k),dict)}
 if len({digest(v) for v in parameters.values()})>1:issues.append('conflicting_parameters')
 ident=next(iter(indices.values())) if indices and not issues else None
 params=next(iter(parameters.values())) if parameters and 'conflicting_parameters' not in issues else None
 return dict(configuration_id=ident,parameters=params,issues=issues,index_fields=indices,parameter_fields=list(parameters),
     status='conflict' if issues else 'explicit' if indices else 'parameters_only' if params is not None else 'not_reported')

def identity(item):
 value=normalize(item)
 if value['issues']:return None
 return value['configuration_id'] if value['configuration_id'] is not None else value['parameters']
