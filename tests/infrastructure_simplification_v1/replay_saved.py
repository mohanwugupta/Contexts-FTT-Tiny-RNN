"""Offline parity harness. No model/worker imports or ledger mutation."""
import argparse,json,pathlib,sqlite3,hashlib

def main():
 p=argparse.ArgumentParser();p.add_argument('--pair',required=True);p.add_argument('--destination',required=True);p.add_argument('--legacy-dispatch',action='store_true');a=p.parse_args()
 from experiments.cloud_open_research_v1.records import unseal
 from experiments.cloud_open_research_v1.contract import digest
 if a.legacy_dispatch:
  from experiments.cloud_open_research_v1.table_companion import cached
  from experiments.cloud_open_research_v1.evidence_tables import query
  from experiments.cloud_open_research_v1.decision_support import diagnostic_query
  from experiments.srn_scaffolding_ab_v1.literature import search
  def execute(root,data,request,parent):
   diagnostic='diagnostic_query' in request;literature='literature_query' in request;spec=request['literature_query'] if literature else request['diagnostic_query'] if diagnostic else request['table_query'];jid=spec.get('job_id',parent)
   if not literature and jid not in data:raise ValueError('Query must select a completed saved job with available tables')
   return search(root,spec) if literature else diagnostic_query(data[jid],spec) if diagnostic else query(data[jid],spec)
 else:
  from experiments.cloud_open_research_v1.evidence_service import cached,execute_query as execute
 report={'mode':'frozen-dispatch' if a.legacy_dispatch else 'consolidated-dispatch','arms':{},'model_calls':0,'numerical_jobs':0}
 for arm in ['catalogue','framing']:
  root=pathlib.Path(a.pair)/arm;before=hashlib.sha256((root/'data/campaign.sqlite').read_bytes()).hexdigest();state=json.loads((root/'research_records/evidence_tables_v1/COMPANION.json').read_text());data={j:cached(root,v['table_record']) for j,v in state['jobs'].items()};rows={}
  for key,entry in state['queries'].items():
   answer=unseal(root/entry['path']);decision=json.loads((root/answer['decision']).read_text());index=answer.get('plan_index')
   if index is None:index=next(i for i in range(len(decision['plans'])) if digest(dict(decision_sha256=hashlib.sha256((root/answer['decision']).read_bytes()).hexdigest(),plan_index=i))==key)
   plan=decision['plans'][index];request=json.loads(plan['request_json']) if 'request_json' in plan else plan.get('request',{})
   try:value=execute(root,data,request,plan.get('parent'))
   except (ValueError,TypeError,KeyError,RecursionError,OverflowError) as error:rows[key]={'error':str(error)}
   else:rows[key]={'result_sha256':digest(value),'rows_sha256':digest(value['rows']),'source_identity':value['source_identity'],'saved_engine_version':answer.get('engine_version')}
  report['arms'][arm]=dict(queries=rows,ledger_unchanged=before==hashlib.sha256((root/'data/campaign.sqlite').read_bytes()).hexdigest())
 pathlib.Path(a.destination).write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({arm:len(v['queries']) for arm,v in report['arms'].items()}))
if __name__=='__main__':main()
