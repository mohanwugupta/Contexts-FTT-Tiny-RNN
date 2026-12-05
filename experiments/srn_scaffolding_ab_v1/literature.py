"""Read-only search of an identical, source-linked pilot library, not web search."""
import json,re
from pathlib import Path
from research_search.common import sha
from experiments.cloud_open_research_v1.contract import digest

def search(root,spec):
 from research_search.common import read
 root=Path(root);d=read(root/'definition.json');meta=d['shared_literature'];p=root/meta['file']
 if sha(p)!=meta['sha256']:raise ValueError('Pinned reference library changed')
 library=read(p);words=set(re.findall(r'[a-z0-9]+',str(spec.get('query','')).lower()))
 rows=[]
 for entry in library['sources']:
  if spec.get('source_id') and spec['source_id']!=entry['source_id']:continue
  score=len(words & set(re.findall(r'[a-z0-9]+',json.dumps(entry).lower())))
  if words and not score and not spec.get('source_id'):continue
  rows.append(dict(entry,match_terms=score))
 rows.sort(key=lambda r:(-r['match_terms'],r['source_id']))
 offset=spec.get('offset',0);limit=spec.get('limit',1)
 if type(offset) is not int or offset<0 or limit is not None and (type(limit) is not int or limit<0):raise ValueError('Nonnegative offset/limit required')
 total=len(rows);rows=rows[offset:] if limit is None else rows[offset:offset+limit]
 columns=spec.get('columns')
 if columns:rows=[{k:r.get(k) for k in columns} for r in rows]
 return dict(identity=digest(dict(source=meta['sha256'],query=spec)),table='literature',rows=rows,total_rows=total,offset=offset,complete=offset+len(rows)>=total,source_identity=meta['sha256'],query=spec,scope='Shared bounded library; curator-written notes grounded in primary-source abstracts/pages verified 2026-12-04. Not full-paper reading, not live web search. No target-paper recipe.',analysis_summary={},sources={meta['file']:meta['sha256']})
