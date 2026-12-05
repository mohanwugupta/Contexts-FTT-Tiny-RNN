"""One source-linked question/evidence packet; no inferred scientific resolution."""
import json
from pathlib import Path
from research_search.common import read,sha
from .contract import digest
from . import records

def packet(root,store,history,board=None):
 from .research_cycle import build,context
 from .decision_support import questions
 from .empirical_flow import summarize
 root=Path(root).resolve();board=board if board is not None else build(root,store,history)
 # Existing prospective questions and sealed interpretations supply all memory;
 # no independently rewritten brief/review-history copies in the prompt.
 state_path=root/'research_records/evidence_tables_v1/COMPANION.json'
 query_index=read(state_path).get('queries',{}) if state_path.exists() else {}
 question_rows=questions(root,query_index)
 from .analysis_owner import view as owner_view
 owners=owner_view(root)
 full=dict(version='question-evidence-memory-v1',evidence=context(board),questions=question_rows,analysis_ownership=owners,advisory=summarize(history),scientific_resolution='Only explicit saved agent assessments; transport/dataset completeness is not success')
 identity=digest(full);path=root/'research_records/question_evidence_v1'/(identity+'.json')
 records.seal(path,full)
 value=dict(version=full['version'],source=str(path.relative_to(root)),sha256=sha(path),evidence=full['evidence'],questions=question_rows[-8:],analysis_ownership=owners,omitted_questions=max(0,len(question_rows)-8),advisory=full['advisory'],scientific_resolution=full['scientific_resolution'],instruction='Read research_memory.evidence for observations and saved interpretations, research_memory.questions for prospective decisions and linked answers, and research_memory.advisory for progress guidance. Full memory is retained at source; no need to request a model reviewer for arithmetic.')
 return value
