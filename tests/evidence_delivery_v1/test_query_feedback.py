from experiments.cloud_open_research_v1.evidence_tables import query,TABLES

def test_list_filter_shorthand_means_membership_but_explicit_eq_stays_literal():
 d=dict(identity='source',coverage={},provenance='fixture',tables={t:[] for t in TABLES})
 d['tables']['human_learning']=[dict(setting_index=0,seed=3,condition=c,loss=.4) for c in ['alternating_A','alternating_B','A_only']]
 r=query(d,{'table':'human_learning','where':{'condition':['alternating_A','alternating_B']}})
 assert len(r['rows'])==2 and r['normalized_where'][0]['op']=='in'
 r=query(d,{'table':'human_learning','where':[{'field':'condition','op':'eq','value':['alternating_A','alternating_B']}]})
 assert r['rows']==[] and r['filter_diagnostics'][0]['source_rows']==3

def test_empty_filtered_result_reports_available_data_without_relaxing_filter():
 d=dict(identity='source',coverage={},provenance='fixture',tables={t:[] for t in TABLES})
 d['tables']['human_learning']=[dict(seed=3,condition='A_only',loss=.4)]
 r=query(d,{'table':'human_learning','where':{'seed':99}})
 assert r['rows']==[] and r['source_table_rows']==1
 assert r['filter_diagnostics'][0]['available_values']==[3]
 assert r['query']['where']=={'seed':99}

def test_explicit_configuration_index_alias_preserves_original_and_conflicts():
 from experiments.cloud_open_research_v1.evidence_tables import setting_metadata
 r=setting_metadata({'configuration_index':0})
 assert r['setting_index']==0 and r['configuration_index']==0
 assert r['setting_index_source']=='configuration_index'
 r=setting_metadata({'setting_index':0,'configuration_index':1})
 assert r['setting_index'] is None and r['setting_index_status']=='conflicting_explicit_fields'
