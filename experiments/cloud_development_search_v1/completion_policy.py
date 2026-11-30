"""Stop new admissions at the original deadline; drain one admitted comparison."""
import time

GRACE_SECONDS=14400
CLOSING_ROLES={'delib_result_critic','delib_pi_decision','result_critic','coordinator_decision'}

class AdmissionClosed(RuntimeError):pass

def validated_limits(definition,baseline):
    grace=definition.get('finish_active_grace_seconds',0)
    if grace:
        if grace!=GRACE_SECONDS or definition.get('finish_active_owner_approved') is not True:
            raise ValueError('Explicit owner-approved completion grace required')
    expected=dict(baseline,wall_seconds=baseline['wall_seconds']+grace)
    if definition.get('limits')!=expected:raise ValueError('Campaign resource definition differs')
    return expected

def deadlines(store,definition,admission_wall_seconds=172800):
    admission=store.get('started')+admission_wall_seconds
    return admission,admission+definition.get('finish_active_grace_seconds',0)

def require_new_admission(store,definition,now=None):
    now=time.time() if now is None else now
    admission,_=deadlines(store,definition)
    if now>=admission:raise AdmissionClosed('Admission deadline reached; no new comparison')
    return now

def require_role_admission(store,definition,role,now=None):
    now=time.time() if now is None else now
    admission,completion=deadlines(store,definition)
    if now<admission:return
    active=store.get('active_comparison')
    if (definition.get('finish_active_owner_approved') is True and active and active.get('admitted_at',admission)>=0
        and active.get('admitted_at',admission)<admission and role in CLOSING_ROLES and now<completion):return
    raise AdmissionClosed('Admission deadline reached; only an admitted comparison may finish')
