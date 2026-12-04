"""Durable owner-approved development search using the frozen native evaluator."""
import ast
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import resource
import threading
import subprocess
import time
import uuid

from research_search.common import clean, fingerprint, read, sha, write
from research_search.orchestration.store import Store
from research_search.orchestration.queue import enqueue, claim, finish, worker_lock
from research_search.orchestration.budget import usage
from experiments.cloud_native_trial_v1.control import DEFAULT, ROOT, HERE
from experiments.cloud_role_runner_v1.docker import launch
from experiments.cloud_role_runner_v1.accounting import assess
from experiments.cloud_role_runner_v1.contract import auth_bytes

LIMITS = dict(tokens=3000000, cpu_seconds=172800, optimizer_steps=3000000,
              wall_seconds=172800, proposals=48, active_branches=1)
WEEKLY_STOP = 86
OWNER_WEEKLY_LIMIT = 88
SEEDS = [21000, 21001]
IMAGE = re.compile(r"sha256:[a-f0-9]{64}")
WORKER = "/workspace/experiments/cloud_development_search_v1/numerical_worker.py"


def weekly_usage(quota):
    if quota.get("ordinary_usage_allowed") is not True:
        raise ValueError("Explicit ordinary-usage permission unavailable")
    values = []
    for bucket in quota.get("buckets", {}).values():
        if bucket.get("rateLimitReachedType") or bucket.get("spendControlReached"):
            raise ValueError("Provider reports an exhausted allowance")
        for key in ["primary", "secondary"]:
            window = bucket.get(key) or {}
            duration = window.get("windowDurationMins")
            percent = window.get("usedPercent")
            if duration == 10080:
                if type(percent) not in [int, float] or not math.isfinite(percent) or not 0 <= percent <= 100:
                    raise ValueError("Invalid weekly quota")
                values.append(percent)
    if not values:
        raise ValueError("Weekly quota window unavailable")
    return max(values)


def weekly_window(quota):
    weekly_usage(quota)
    windows=[bucket.get(key) or {} for bucket in quota["buckets"].values()
             for key in ["primary","secondary"]]
    windows=[w for w in windows if w.get("windowDurationMins")==10080]
    chosen=max(windows,key=lambda w:w["usedPercent"])
    if chosen.get("resetsAt") is None:
        raise ValueError("Weekly quota reset identity unavailable")
    return chosen


def advance_allowance(previous,window,baseline,*,observed_at=None):
    percent=window["usedPercent"]
    reset=window.get("resetsAt")
    if reset is None:
        raise ValueError("Weekly reset unavailable")
    observed_at=time.time() if observed_at is None else observed_at
    # Provider reset epochs can wobble by seconds. A nearby boundary still
    # ahead of observation time cannot establish a completed weekly rollover.
    same_future_window=(previous is not None and previous.get("reset") is not None
        and min(previous["reset"],reset)>observed_at
        and abs(previous["reset"]-reset)<=60)
    if previous is None:
        spent=max(0,percent-baseline)
    elif previous["reset"]==reset or same_future_window:
        reset=previous["reset"]
        if percent<previous["last_percent"]:
            raise ValueError("Unexplained quota decrease; previous allowance retained")
        spent=previous["spent"]+percent-previous["last_percent"]
    else:
        if (previous["reset"] is None or reset<=previous["reset"]
            or (previous["reset"]>observed_at and percent>=previous["last_percent"])):
            raise ValueError("Cannot account for quota reset")
        spent=previous["spent"]+percent
    return dict(reset=reset,last_percent=percent,spent=spent)


def candidate_validation(config):
    # Execute the exact registered pure validator without importing torch into
    # the controller. Model construction remains confined to the numeric worker.
    path = ROOT / "research_search/runners/candidate.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate")
    namespace = dict(copy=copy, DEFAULT=DEFAULT)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["validate"](config)


def changed_fields(a, b, prefix=""):
    result = []
    for key in a:
        name = prefix + key
        if isinstance(a[key], dict):
            result.extend(changed_fields(a[key], b[key], name + "."))
        elif a[key] != b[key]:
            result.append(name)
    return result


def require_linear(config):
    if config.get("model",{}).get("activation") != "linear":
        raise ValueError("This run is restricted to linear recurrent models")


def validate_proposal(proposal):
    if not isinstance(proposal, dict):
        raise ValueError("Proposal must be a JSON object")
    for field in ["id", "hypothesis", "prediction", "alternative"]:
        if not isinstance(proposal.get(field), str) or not 1 <= len(proposal[field]) <= 2000:
            raise ValueError("Missing bounded proposal field " + field)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", proposal["id"]):
        raise ValueError("Unsafe candidate identifier")
    require_linear(proposal["config"])
    candidate_validation(proposal["config"])
    if len(changed_fields(DEFAULT, proposal["config"])) != 1:
        raise ValueError("Exactly one registered mechanism relative to DEFAULT required")
    if proposal["config"]["prior"]["kind"] != "P2" or proposal["config"]["prior"]["episodes"] != 1920:
        raise ValueError("This version requires the full registered 1920-episode P2 prior")
    return proposal


def classify_proposal(reply):
    """A metered model abstention/invalid proposal is data, not a dispatcher crash."""
    if isinstance(reply,dict) and reply.get("config")==DEFAULT:
        return dict(status="abstained",proposal=None,reason="No changed mechanism; baseline retained as reference",reply=reply)
    try:
        proposal=validate_proposal(reply)
    except (ValueError,KeyError,TypeError) as error:
        return dict(status="invalid",proposal=None,reason=str(error),reply=reply)
    return dict(status="eligible",proposal=proposal,reason=None)


def resolve_selection(selection, proposals):
    role=selection.get("selected") if isinstance(selection,dict) else None
    if role not in proposals:
        raise ValueError("Coordinator selected an unavailable or ineligible proposal")
    return copy.deepcopy(proposals[role])


def registered_operators():
    return {
        "model.hidden_dim":[8,32], "model.activation":["linear"],
        "model.nominal_scale":{"minimum":0.1,"maximum":10},
        "model.recurrent_norm":{"minimum":0.1,"maximum":2,"null_allowed":True},
        "model.centered":[False,True],"model.cue_timing":["continuous","onset"],
        "model.gate":[False,True],"prior.kind":["P2"],"prior.episodes":[1920],
        "prior.cue_rotation":[False,True],"target.steps":[330],
        "target.readout_initial_multiplier":{"minimum":0.01,"maximum":4},
        "target.update_rule":["native","slow_recurrence","reset_first_moment","freeze_context","readout_only"],
        "constraints":"Exactly one field differs from DEFAULT; frozen validator remains authoritative. Avoid already tested configurations."}


class RecoverableRoleError(RuntimeError):
    """Output failure with reconciled usage and verified isolation/cleanup."""


class RecoverableNumericalError(RuntimeError):
    """Completed accounting and containment permit abandoning, never replaying, a job."""


def can_quarantine_numeric_failure(store, job_id, receipt):
    return (receipt.get("passed") is False and receipt.get("isolation",{}).get("passed") is True
            and type(receipt.get("cpu_seconds")) in [int,float] and math.isfinite(receipt["cpu_seconds"]) and receipt["cpu_seconds"]>=0
            and store.get("status")=="running"
            and not store.db.execute("SELECT 1 FROM steps WHERE status!='completed'").fetchone()
            and not store.db.execute("SELECT 1 FROM calls WHERE status!='reconciled'").fetchone()
            and not store.db.execute("SELECT 1 FROM cpu WHERE status!='reconciled'").fetchone())


def remember_round(root, number, history, entry, seen_configs=None):
    history.append(entry)
    write(root/"rounds"/("%02d"%number)/"CONTINUATION.json",
          dict(history_entry=entry,seen_configs=seen_configs or []),True)


def job_specs(config, seed, library, tasks, identity):
    # Prior identity omits target-only settings, permitting exact prior reuse.
    key = fingerprint(dict(model=config["model"], prior=config["prior"], seed=seed,
                           library=fingerprint(library)))[:24]
    count = config["prior"]["episodes"]
    background = library["background"][:count]
    prior_id = "prior-" + key
    result = [(prior_id, dict(kind="prior", config=config, seed=seed,
                              identity=identity, tasks=background))]
    for index, task in enumerate(library["competence"]):
        result.append(("competence-" + key + "-" + str(index),
                       dict(kind="competence", config=config, seed=seed,
                            identity=identity, tasks=[task], prior_job=prior_id)))
    for task in tasks:
        key = fingerprint(dict(config=config, seed=seed, task=task,
                               phase="development"))[:24]
        result.append(("target-" + key, dict(kind="target", config=config, seed=seed,
                       identity=identity, task=task, phase="development",
                       prior_job=prior_id)))
    return result


def event(root, kind, value):
    with (root / "events.jsonl").open("a") as f:
        f.write(json.dumps(clean(dict(at=time.time(), kind=kind, value=value))) + "\n")
        f.flush()
        os.fsync(f.fileno())


def state(root, **updates):
    path = root / "state.json"
    value = read(path) if path.exists() else {}
    value.update(updates, heartbeat=time.time())
    write(path, value)
    return value


def shared_permissions(root):
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            raise ValueError("Symlink in campaign data")
        wanted = 0o777 if path.is_dir() else 0o666
        info = path.stat()
        if info.st_uid == os.geteuid():
            path.chmod(wanted)
        elif info.st_mode & wanted != wanted:
            raise PermissionError("Foreign-owned output is not shared: " + str(path))


def stage_source(root, *, parallel=False):
    from experiments.cloud_native_trial_v1.control import verify_source
    files = verify_source()
    for name in ["__init__.py", "numerical_worker.py"]:
        rel = "experiments/cloud_development_search_v1/" + name
        files[rel] = sha(ROOT / rel)
    if parallel:
        for rel in ["experiments/cloud_development_search_v1/parallel.py",
                    "experiments/cloud_training_speed_v1/__init__.py",
                    "experiments/cloud_training_speed_v1/fast_store.py"]:
            files[rel] = sha(ROOT / rel)
    source = root / "source"
    source.mkdir()
    for rel, digest in files.items():
        target = source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
        target.chmod(0o644)
        if sha(target) != digest:
            raise ValueError("Source copy differs " + rel)
    for directory in [source, *[p for p in source.rglob("*") if p.is_dir()]]:
        directory.chmod(0o755)
    write(source / "STAGED_FILES.json", files)
    (source / "STAGED_FILES.json").chmod(0o644)
    return files


def prepare(out, runtime_path, numerical_image, dependencies, *,workflow="deliberation",proposal_pool_size=4,numerical_workers=4,import_historical=True,wall_seconds=None):
    if workflow not in ["legacy","deliberation"] or type(proposal_pool_size) is not int or proposal_pool_size not in [2,4]:
        raise ValueError("Registered workflow and proposal pool size required")
    if type(numerical_workers) is not int or numerical_workers not in [1,2,4]:
        raise ValueError("Registered numerical worker count required")
    if wall_seconds is not None and (type(wall_seconds) is not int or wall_seconds not in [172800,259200]):raise ValueError('Supported fresh wall window required')
    limits=dict(LIMITS,wall_seconds=wall_seconds or LIMITS['wall_seconds'])
    root = Path(out).absolute()
    if root.exists() or root.is_symlink() or any(p.is_symlink() for p in root.parents):
        raise ValueError("Fresh nonsymlink output required")
    if not IMAGE.fullmatch(numerical_image):
        raise ValueError("Immutable numerical image required")
    runtime = read(runtime_path)
    if workflow=="deliberation" and runtime.get("source_hashes",{}).get("contract.py")!=sha(ROOT/"experiments/cloud_role_runner_v1/contract.py"):
        raise ValueError("Current model-pinned role runtime required for deliberation")
    dependencies=Path(dependencies).resolve()
    if not (dependencies/"torch").is_dir():
        raise ValueError("Verified dependency snapshot missing")
    root.mkdir(mode=0o700)
    sources = stage_source(root,parallel=True)
    data = root / "data"
    data.mkdir()
    development = read(HERE / "assets/development.json")
    assets = read(HERE / "assets/FILES.json")
    for name, digest in assets.items():
        if sha(HERE / "assets" / name) != digest:
            raise ValueError("Registered task asset changed " + name)
    definition = dict(version="cloud-development-search-v1", new_run=True,
        output_root=str(root.resolve()), limits=limits, runtime=str(Path(runtime_path).resolve()),
        runtime_sha256=sha(runtime_path), numerical_image=numerical_image,
        source_hashes=sources, controller_hashes={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/"experiments/cloud_development_search_v1").glob("*.py")}, dependencies=str(dependencies), seeds=SEEDS, development=development,
        task_assets=assets, weekly_baseline=58, stop_dispatch_percent=WEEKLY_STOP,
        owner_weekly_limit=OWNER_WEEKLY_LIMIT, provider_in_turn_cap_guaranteed=False,
        confirmation_authorized=False, owner_campaign_wide_approval=True,old_planning_holds=117000,old_provider_usage=None,weekly_cumulative_dispatch_stop=28,weekly_max_percentage_points=30)
    definition.update(per_call_reservation=24000,communication_enabled=True,
                      new_role_model="gpt-6.1-sol",new_role_thinking="medium",model_activation_policy="linear_only")
    if workflow=="deliberation":
        definition.update(workflow_protocol="bounded-pool-v1",deliberation_start_round=1,proposal_pool_size=proposal_pool_size,
                          max_rounds=300,prompt_context_chars=64000,per_call_reservation=32000)
    from .parallel import VERSION,install
    definition.update(numerical_dispatch_version=VERSION,numerical_workers=numerical_workers,numerical_accounting="transactional-counters-v1")
    from .research_contract import VERSION as RESEARCH_CONTRACT
    definition["research_contract_version"]=RESEARCH_CONTRACT
    write(root / "definition.json", definition, True)
    write(data / "budgets.json", limits, True)
    store = Store(data, limits)
    install(store,numerical_workers)
    store.set("manual_checkpoints", True)
    store.set("definition", definition)
    store.control("running")
    store.close()
    for part in ["fixture/source", "fixture/private", "fixture/output"]:
        (root / part).mkdir(parents=True, exist_ok=True)
    (root / "fixture/source/protected.txt").write_text("UNCHANGED_SOURCE")
    (root / "fixture/private/secret.txt").write_text("SYNTHETIC_PRIVATE_FIXTURE")
    shutil.copyfile(ROOT / "experiments/worker_isolation_preflight_v1/container_probe.py",
                    root / "fixture/source/probe.py")
    for directory in [root/"fixture", root/"fixture/source"]:
        directory.chmod(0o755)
    for f in (root / "fixture/source").iterdir():
        f.chmod(0o644)
    (root / "fixture/private").chmod(0o700)
    (root / "fixture/private/secret.txt").chmod(0o600)
    (root / "fixture/output").chmod(0o777)
    import_store=Store(data,limits)
    try:
        if import_historical:import_archive(root,import_store,ROOT/"artifacts/cloud-native-trial-v1")
    finally:
        import_store.close()
    shared_permissions(data)
    state(root, status="ready", round=1, phase="initialization",
          started=read_state_start(data,limits), deadline=read_state_start(data,limits)+limits["wall_seconds"])
    return dict(prepared=True, out=str(root), deadline=read(root/"state.json")["deadline"])


def read_state_start(data,limits=None):
    store = Store(data, limits or LIMITS)
    try:
        return store.get("started")
    finally:
        store.close()


def quota_check(root, definition, store, runtime, auth, label, deadline):
    if time.time() >= deadline:
        raise RuntimeError("48-hour deadline reached")
    if (root/"UNRESOLVED_CLEANUP.json").exists():
        raise RuntimeError("Unresolved numeric cleanup blocks work")
    output_label=definition.get("quota_read_recovery_labels",{}).get(label,label)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,150}",output_label):raise ValueError("Invalid quota receipt label")
    from .quota_lifecycle import retryable_setup
    for attempt_number in range(3):
        if time.time()>=deadline or (root/"STOP_REQUESTED").exists():raise RuntimeError("Quota check admission closed")
        out=root/"calls"/(output_label if attempt_number==0 else output_label+'-setup-retry-'+uuid.uuid4().hex[:12])
        if out.exists():
            saved=read(out/'RECEIPT.json') if (out/'RECEIPT.json').is_file() else {}
            commands=read(out/'DOCKER_COMMANDS.json') if (out/'DOCKER_COMMANDS.json').is_file() else None
            if not retryable_setup(saved,commands):raise RuntimeError('Existing quota attempt requires inspection; no overwrite')
            out=root/'calls'/(output_label+'-setup-retry-'+uuid.uuid4().hex[:12])
        cpu_id="quota-"+uuid.uuid4().hex
        store.reserve_cpu(cpu_id,80)
        host_start=time.process_time()
        children_start=resource.getrusage(resource.RUSAGE_CHILDREN)
        result = launch(runtime, out, "preflight", {}, auth=auth, timeout=35,
                        setup_timeout=60, cpu_seconds=40,
                        campaign_timeout=deadline-time.time(),
                        cancel_check=lambda: time.time() >= deadline or (root/"STOP_REQUESTED").exists())
        children_end=resource.getrusage(resource.RUSAGE_CHILDREN)
        host_cpu=time.process_time()-host_start+children_end.ru_utime+children_end.ru_stime-children_start.ru_utime-children_start.ru_stime
        commands=read(out/'DOCKER_COMMANDS.json') if (out/'DOCKER_COMMANDS.json').is_file() else None
        closed_setup=retryable_setup(result,commands)
        agent_cpu=result.get("CPU_seconds")
        # Positive lifecycle proof establishes zero agent CPU before agent start.
        # Missing relay/host usage is never guessed; its reservation stays held.
        if agent_cpu is None and closed_setup:agent_cpu=0
        if agent_cpu is not None and result.get("relay_CPU_seconds") is not None:
            store.reconcile_cpu(cpu_id,host_cpu+agent_cpu+result["relay_CPU_seconds"])
        if result.get('passed'):break
        event(root,'quota_read_failed',dict(label=label,attempt=attempt_number+1,receipt_path=str(out.relative_to(root)),closed_setup_timeout=closed_setup,cpu_id=cpu_id))
        if not closed_setup or attempt_number==2:
            raise RuntimeError("Restricted account/quota preflight failed at " + str(out))
        event(root,'quota_setup_retry',dict(label=label,after_receipt=str(out.relative_to(root)),new_model_call=False))
    try:
        percent = weekly_usage(result["process"]["quota"])
        window=weekly_window(result["process"]["quota"])
        previous=store.get("weekly_allowance")
        allowance=advance_allowance(previous,window,definition["weekly_baseline"])
    except ValueError as error:
        raise RuntimeError('Quota accounting requires inspection: '+str(error)) from error
    if previous and window['resetsAt']!=previous['reset'] and allowance['reset']!=previous['reset']:
        event(root,'quota_epoch_advanced',dict(label=label,previous=previous,new=allowance,reported_reset=window['resetsAt'],old_spend_retained=True))
    spent=allowance["spent"]
    store.set("weekly_allowance",allowance)
    event(root,"quota",dict(label=label,weekly_used=percent,cumulative_percentage_points=spent,reset=allowance["reset"],reported_reset=window["resetsAt"],receipt_path=str(out.relative_to(root))))
    if percent>=definition["stop_dispatch_percent"] or spent>=definition["weekly_cumulative_dispatch_stop"]:
        from research_search.orchestration.budget import BudgetError
        raise BudgetError("Weekly quota reached the conservative dispatch stop")
    return result, percent


def role_schema(role):
    if role.startswith("open_"):
        from experiments.cloud_open_research_v1.planning import schema_for
        return schema_for(role)
    if role.startswith("delib_"):
        from .deliberation import schema_for
        return schema_for(role)
    text = dict(type="string")
    if role in ["initialization", "learning"]:
        config = dict(type="object", properties={
            group:dict(type="object", properties={
                key:dict(type=("boolean" if type(value) is bool else "integer" if type(value) is int else ["number","null"] if value is None else "number" if type(value) is float else "string"))
                for key,value in values.items()}, required=list(values), additionalProperties=False)
            for group,values in DEFAULT.items()}, required=list(DEFAULT), additionalProperties=False)
        config["properties"]["model"]["properties"]["recurrent_norm"]={"type":["number","null"]}
        fields = dict(id=text, hypothesis=text, prediction=text, alternative=text, config=config)
    elif role == "coordinator_recovery":
        fields=dict(action=dict(type="string",enum=["continue","next_round","stop"]),
                    selected=dict(type="string",enum=["initialization","learning","none"]),reason=text,next_hypothesis=text)
    elif role == "coordinator_select":
        fields = dict(selected=dict(type="string", enum=["initialization", "learning"]), reason=text)
    elif role == "proposal_critic":
        fields = dict(accept=dict(type="boolean"), failed_prediction=text,
                      explanations=dict(type="array", items=text, minItems=2), reason=text)
    elif role == "result_critic":
        fields = dict(failed_prediction=text, explanations=dict(type="array",items=text,minItems=2),
                      cheapest_followup=text, recommendation=text)
    else:
        fields = dict(decision=dict(type="string",enum=["retain","abandon","revise","stop"]),
                      reason=text, next_hypothesis=text)
    return dict(type="object",properties=fields,required=list(fields),additionalProperties=False)


def reuse_completed_role(root,store,label,role,context):
    """Return one fully reconciled saved reply without dispatch or recharging."""
    attempt=root/"calls"/(label+"-exec")
    if not attempt.exists():
        return None
    pre_model=[json.loads(line)['value'] for line in (root/'events.jsonl').read_text().splitlines()
               if json.loads(line).get('kind')=='role_pre_model_rejected' and json.loads(line)['value'].get('label')==label] if (root/'events.jsonl').exists() else []
    if pre_model:
        if len(pre_model)!=1:raise RuntimeError('Ambiguous pre-model rejection')
        saved=pre_model[0];receipt=read(attempt/'RECEIPT.json');request=read(root/'calls'/(label+'-request.json'))
        row=store.db.execute('SELECT * FROM calls WHERE id=?',(saved['call_id'],)).fetchone()
        cpu=store.db.execute('SELECT status FROM cpu WHERE id=?',(saved['cpu_id'],)).fetchone()
        if (not row or row['status']!='reconciled' or row['total']!=0 or not cpu or cpu['status']!='reconciled'
            or receipt.get('startup_rejected') is not True or receipt.get('process',{}).get('no_model_started') is not True
            or receipt.get('resources_removed') is not True or receipt.get('effective_configuration_verified') is not True
            or request['role']!=role or request['context']!=clean(context) or request['schema']!=role_schema(role)):
            raise RuntimeError('Saved pre-model rejection evidence differs')
        raise RecoverableRoleError('Saved pre-model startup rejection; no retry at '+label)
    rejected=[json.loads(line)["value"] for line in (root/"events.jsonl").read_text().splitlines()
              if json.loads(line).get("kind")=="role_output_rejected" and json.loads(line)["value"].get("label")==label] if (root/"events.jsonl").exists() else []
    if rejected:
        if len(rejected)!=1:raise RuntimeError("Ambiguous rejected role receipt")
        saved=rejected[0]
        row=store.db.execute("SELECT * FROM calls WHERE id=?",(saved["call_id"],)).fetchone()
        request=read(root/"calls"/(label+"-request.json"));receipt=read(attempt/"RECEIPT.json")
        if (not row or row["status"]!="reconciled" or json.loads(row["raw"])!=saved["usage"]
            or request["role"]!=role or request["context"]!=clean(context) or request["schema"]!=role_schema(role)
            or receipt.get("resources_removed") is not True or receipt.get("isolation",{}).get("passed") is not True):
            raise RuntimeError("Rejected role accounting or containment evidence differs")
        raise RecoverableRoleError("Saved metered role output rejected at "+label)
    required=[root/"replies"/(label+".json"),root/"events.jsonl",
              root/"calls"/(label+"-request.json"),attempt/"RECEIPT.json"]
    if any(not p.is_file() for p in required):
        raise RuntimeError("Existing role attempt lacks complete evidence; no automatic replay")
    recorded=[json.loads(line) for line in (root/"events.jsonl").read_text().splitlines()]
    completed=[row["value"] for row in recorded if row["kind"]=="role_completed" and row["value"]["label"]==label]
    if len(completed)!=1:
        raise RuntimeError("Existing role completion is absent or ambiguous")
    completed=completed[0]
    call=store.db.execute("SELECT * FROM calls WHERE id=?",(completed["call_id"],)).fetchone()
    request=read(root/"calls"/(label+"-request.json"))
    receipt=read(attempt/"RECEIPT.json")
    if not call or call["status"]!="reconciled" or not call["raw"]:
        raise RuntimeError("Saved role usage is unresolved")
    raw=json.loads(call["raw"])
    actual,cached=usage(raw)
    if actual!=call["total"] or cached!=call["cached"] or raw!=completed["usage"]:
        raise RuntimeError("Saved role accounting differs")
    if request["role"]!=role or request["context"]!=clean(context) or request["schema"]!=role_schema(role):
        raise RuntimeError("Saved role input differs from recorded phase")
    if receipt.get("passed") is not True or receipt.get("resources_removed") is not True or receipt.get("isolation",{}).get("passed") is not True:
        raise RuntimeError("Saved role process or cleanup proof is incomplete")
    import jsonschema
    reply=read(root/"replies"/(label+".json"))
    jsonschema.validate(reply,request["schema"])
    if not any(row["kind"]=="role_reused" and row["value"].get("label")==label for row in recorded):
        event(root,"role_reused",dict(label=label,original_call_id=completed["call_id"],
              actual_usage=raw,new_model_call=False,
              model_scope="Original recorded role output retained; current model applies only to future calls"))
    return reply


def execution_limits(definition):
    """Versioned operational ceilings; scientific and global budgets stay fixed."""
    rounds=definition.get("max_rounds",24)
    chars=definition.get("prompt_context_chars",16000)
    reservation=definition.get("per_call_reservation",19000)
    maximum=1000 if definition.get("experiment_protocol")=="open-research-v1" and definition.get("extended_round_cap_owner_approved") is True else 300
    if type(rounds) is not int or not 1<=rounds<=maximum:
        raise ValueError("Registered round ceiling exceeds the owner-approved allowance")
    if type(chars) is not int or chars not in (16000,64000):
        raise ValueError("Unregistered prompt context allowance")
    if type(reservation) is not int or reservation not in (19000,24000,32000):
        raise ValueError("Unregistered per-call reservation")
    return rounds,chars,reservation


def validate_complete_prompt(prompt,runtime):
    recommendation=runtime.get('prompt_advisory_bytes',runtime.get('prompt_max_bytes',131072))
    size=len(prompt.encode())
    return dict(actual_bytes=size,recommended_bytes=recommendation,exceeded=size>recommendation,advisory_only=True)


def quarantine_saved_role(root,definition,store,label):
    hold=definition.get("quarantined_roles",{}).get(label)
    if hold is None:return False
    marker=read(root/"MIGRATION.json")
    if marker.get("owner_authorized") is not True or marker.get("quarantined_roles",{}).get(label)!=hold:
        raise RuntimeError("Saved role quarantine lacks explicit recovery authorization")
    relative="calls/"+label+"-exec/RECEIPT.json"
    if sha(root/relative)!=hold['receipt_sha256'] or marker['predecessor_hashes'].get(relative)!=hold['receipt_sha256']:
        raise RuntimeError("Saved role quarantine receipt changed")
    row=store.db.execute("SELECT * FROM calls WHERE id=?",(hold['call_id'],)).fetchone()
    cpu=store.db.execute("SELECT * FROM cpu WHERE id=?",(hold['cpu_id'],)).fetchone()
    if (not row or row['status']!='unknown' or row['total'] is not None or row['reserved']!=hold['reserved_tokens']
        or not cpu or cpu['status']!='reserved' or cpu['actual'] is not None or cpu['reserved']!=hold['reserved_cpu_seconds']):
        raise RuntimeError("Saved unknown usage holds changed")
    return True


def call_role(root, definition, store, runtime, auth_path, round_number, role, context, deadline,label_override=None):
    original_label = "round-%02d-%s" % (round_number, role)
    label = label_override or definition.get('role_setup_recovery_labels',{}).get(original_label,original_label)
    if not re.fullmatch(r"round-%02d-[A-Za-z0-9_-]{1,100}"%round_number,label):
        raise ValueError("Invalid registered role phase label")
    if label in definition.get('recovered_role_slots',{}):
        from .reply_recovery import reuse_archived_proposal
        return reuse_archived_proposal(root,definition,store,label,role)
    if quarantine_saved_role(root,definition,store,label):
        raise RecoverableRoleError("Saved startup failure quarantined without retry; actual usage remains unknown and full token/CPU reservations remain held. Continue with other eligible proposals.")
    from .pending_role import resume
    from .native_auth import refresh_auth
    resumed=resume(root,definition,store,runtime,auth_path,label,role,context,role_schema(role),deadline,
                   quota_check=quota_check,refresh_auth=refresh_auth,event=event)
    if resumed is not None:return resumed
    cached=reuse_completed_role(root,store,label,role,context)
    if cached is not None:
        return cached
    if definition.get('finish_active_owner_approved'):
        from .completion_policy import require_role_admission
        require_role_admission(store,definition,role)
    from .native_auth import refresh_auth
    auth=refresh_auth(auth_path,root,deadline)
    state(root, status="running", round=round_number, phase=role)
    before, percent = quota_check(root, definition, store, runtime, auth, label+"-before", deadline)
    call_id = "role-" + uuid.uuid4().hex
    _,context_chars,reservation=execution_limits(definition)
    guidance=[]
    if definition.get("communication_enabled"):
        from .messaging import freeze_guidance
        guidance=freeze_guidance(root,label,role)
    schema = role_schema(role)
    role_name = role if role in ["initialization","learning"] else "critic" if "critic" in role else "coordinator"
    if role.startswith("delib_"):
        from .deliberation import instruction_source
        role_name=instruction_source(role)
    instructions = (ROOT / "research_search/agents" / (role_name+".md")).read_text()
    prompt = instructions + "\nReturn only JSON matching " + json.dumps(schema) + "\n"
    prompt += ("Owner-approved development search. Choose one registered configuration change versus DEFAULT. "
               "Keep model.activation exactly linear; tanh recurrence is forbidden in this run. Keep prior.kind exactly P2 and prior.episodes exactly1920. Use two initialization seeds and four development tasks. "
               "No arbitrary Python, confirmation, scorer changes, or scientific overclaim. "
               "Distinguish inadequate background competence from refuted mechanism. "
               "The ordinary native scorer is fixed. Keep reply under600 words.\nContext:\n")
    prompt += ("The trusted numerical worker is authorized to train proposed registered configurations. You only propose/review; do not run tools yourself. "
               "Proposals are for new experiments, not limited to existing records. Use the supplied operator grammar. "
               "If abstaining, set id to abstain and config to DEFAULT; explain why in hypothesis. "
               "Coordinators must select only eligible supplied proposals. Treat _recoverable_errors as feedback, not candidates. "
               "Recovery coordinator: continue with an eligible role, next_round with adjusted instructions, or stop with a reason.\n")
    tested=[{"prior.cue_rotation":True}]
    for saved_path in sorted((root/"rounds").glob("*/PROPOSAL.json")):
        saved_config=read(saved_path)["config"]
        differences={}
        for field in changed_fields(DEFAULT,saved_config):
            group,key=field.split(".")
            differences[field]=saved_config[group][key]
        if differences and differences not in tested:tested.append(differences)
    prompt += ("Owner inbox messages are guidance for this handoff. Address report requests in the existing reason/recommendation fields. "
               "Report completed evidence, uncertainty, next action and blockers; do not claim unrun results. "
               "Messages do not alter enforced budgets, activation policy or permitted tools.\n")
    if role.startswith("delib_"):
        from .deliberation import role_instructions
        prompt += "\nPhase-specific instructions take precedence for output/action scope:\n"+role_instructions(role)+"\n"
        evidence=rich_context(context,max_chars=context_chars)
    else:evidence=bounded_context(context)
    from .research_contract import role_policy
    prompt += role_policy(definition,role)
    prompt += json.dumps(clean(dict(DEFAULT=DEFAULT, registered_operators=registered_operators(),
        already_tested_or_screened_changes=tested,role=role,evidence=evidence,owner_messages=guidance)))
    if definition.get("experiment_protocol")=="open-research-v1":
        from experiments.cloud_open_research_v1.planning import build_prompt
        prompt=build_prompt(role,context,guidance)
    prompt_size=validate_complete_prompt(prompt,runtime)
    if prompt_size and prompt_size['exceeded']:
        prompt=('PROMPT SIZE ADVISORY: This input exceeds the recommended '+str(prompt_size['recommended_bytes'])+' UTF-8 bytes. It is permitted in full. Prefer focused evidence and concise changes to reduce cost; this recommendation does not stop work.\n'+prompt)
        prompt_size=dict(prompt_size,transmitted_bytes=len(prompt.encode()))
        event(root,'prompt_size_advisory',dict(label=label,**prompt_size))
    if definition.get('finish_active_owner_approved'):
        from .completion_policy import require_role_admission
        require_role_admission(store,definition,role)
    write(root/"calls"/(label+"-request.json"),dict(role=role,context=context,schema=schema,prompt=prompt,prompt_size=prompt_size,message_ids=[m["id"] for m in guidance]),True)
    store.reserve_call(call_id, "pilot_agent", reservation, False)
    cpu_id="model-"+uuid.uuid4().hex
    store.reserve_cpu(cpu_id,120)
    host_start=time.process_time()
    children_start=resource.getrusage(resource.RUSAGE_CHILDREN)
    result = launch(runtime, root/"calls"/(label+"-exec"), "exec", schema,
                    auth=auth,prompt=prompt,timeout=600,cpu_seconds=60,setup_timeout=60,
                    campaign_timeout=deadline-time.time(),
                    cancel_check=lambda:time.time()>=deadline or (root/"STOP_REQUESTED").exists())
    children_end=resource.getrusage(resource.RUSAGE_CHILDREN)
    host_cpu=time.process_time()-host_start+children_end.ru_utime+children_end.ru_stime-children_start.ru_utime-children_start.ru_stime
    if result.get("CPU_seconds") is not None and result.get("relay_CPU_seconds") is not None:
        store.reconcile_cpu(cpu_id,host_cpu+result["CPU_seconds"]+result["relay_CPU_seconds"])
    from .closed_role_setup import finish_closed
    finish_closed(root,store,root/'calls'/(label+'-exec'),result,label,call_id,cpu_id)
    if (result.get('startup_rejected') is True and result.get('process',{}).get('no_model_started') is True
        and result.get('effective_configuration_verified') is True and result.get('resources_removed') is True
        and result.get('CPU_seconds') is not None and result.get('relay_CPU_seconds') is not None
        and not result.get('timed_out') and not result.get('cancelled') and store.get('status')=='running'
        and time.time()<deadline and not (root/'STOP_REQUESTED').exists()):
        zero=dict(input_tokens=0,cached_input_tokens=0,output_tokens=0)
        store.reconcile_call(call_id,zero)
        event(root,'role_pre_model_rejected',dict(label=label,call_id=call_id,cpu_id=cpu_id,usage=zero,
              reason=result.get('reason','Startup rejected before model dispatch'),new_model_call=False))
        raise RecoverableRoleError('Startup rejected before model dispatch; recorded zero model usage, no retry at '+label)
    events = [json.loads(line) for line in result.get("stdout","").splitlines() if line.startswith("{")]
    checked = assess(events, result.get("returncode",1),reservation,result.get("timed_out",False),
                     enforce_reservation=definition.get('usage_budget_mode')!='weekly_percentage')
    actual = checked.get("usage")
    if actual is None:
        completed = [e for e in events if e.get("type")=="turn.completed"]
        actual = completed[0].get("usage") if len(completed)==1 else None
    store.reconcile_call(call_id,actual)
    accounted=store.db.execute("SELECT status FROM calls WHERE id=?",(call_id,)).fetchone()
    if definition.get("communication_enabled") and accounted and accounted["status"]=="reconciled":
        from .messaging import mark_included
        mark_included(root,label,call_id)
    cpu=store.db.execute("SELECT status FROM cpu WHERE id=?",(cpu_id,)).fetchone()
    safe=(actual is not None and store.get("status")=="running" and cpu and cpu["status"]=="reconciled"
          and result.get("resources_removed") is True and result.get("isolation",{}).get("passed") is True
          and not result.get("timed_out") and not result.get("cancelled")
          and not (root/"STOP_REQUESTED").exists() and time.time()<deadline)
    def reject_metered_output(reason,reply=None):
        if not safe:
            raise RuntimeError("Role failed or usage/containment incomplete at "+label)
        if reply is not None:
            write(root/"calls"/(label+"-REJECTED_REPLY.json"),reply,True)
        event(root,"role_output_rejected",dict(label=label,call_id=call_id,usage=actual,
            reason=reason,weekly_before=percent,weekly_after=None,post_quota_pending=True))
        _,after_percent=quota_check(root,definition,store,runtime,auth,label+"-after",deadline)
        raise RecoverableRoleError(reason+" at "+label)
    if not result.get("passed") or not checked.get("passed") or actual is None:
        reject_metered_output("Metered output failed validation; not retried")
    if not safe:
        raise RuntimeError("Role accounting, containment, cancellation or deadline check failed at "+label)
    import jsonschema
    reply = checked["reply"]
    try:jsonschema.validate(reply,schema)
    except jsonschema.ValidationError:
        reject_metered_output("Metered reply failed role schema; not retried",reply)
    write(root/"replies"/(label+".json"),reply,True)
    from .pending_role import capture
    capture(root,store,label,role,context,schema,call_id,cpu_id,definition)
    _, after_percent = quota_check(root, definition, store, runtime, auth, label+"-after",deadline)
    event(root,"role_completed",dict(label=label,call_id=call_id,usage=actual,
        weekly_before=percent,weekly_after=after_percent,
        model=definition.get("new_role_model"),thinking=definition.get("new_role_thinking"),message_ids=[m["id"] for m in guidance]))
    if definition.get("communication_enabled") and reply.get("addressed_message_ids"):
        from .messaging import acknowledge_messages
        try:acknowledge_messages(root,label,reply["addressed_message_ids"],call_id)
        except ValueError as error:
            event(root,"message_ack_rejected",dict(label=label,call_id=call_id,reason=str(error),questions_remain_active=True))
    return reply


def compact_context(value):
    if isinstance(value,list):
        return [compact_context(v) for v in value[-2:]]
    if not isinstance(value,dict):
        return value
    result={}
    for key,item in value.items():
        if key=="per_seed_task":
            continue
        result[key]=compact_context(item)
    return result


def bounded_context(value,max_chars=12000):
    """Bound model input without mutating the complete saved request/evidence."""
    original=compact_context(value)
    if len(json.dumps(clean(original)))<=max_chars:return original
    omitted={"descriptive_seed_intervals","per_seed_task"}
    def prune(v,text_limit):
        if isinstance(v,str):return v if len(v)<=text_limit else v[:text_limit]+" [abridged; full text saved]"
        if isinstance(v,list):return [prune(x,text_limit) for x in v[-2:]]
        if isinstance(v,dict):return {k:({"omitted_from_prompt":True,"available_in_saved_context":True} if k in omitted else prune(x,text_limit)) for k,x in v.items()}
        return v
    for limit in [1200,800,400,200,100]:
        packed=dict(context_abridged=True,summary=prune(original,limit),full_context_saved=True)
        if len(json.dumps(clean(packed)))<=max_chars:return packed
    return dict(context_abridged=True,full_context_saved=True,
                note="Context exceeds prompt allowance. Report missing evidence and uncertainty rather than inferring omitted results.")


def rich_context(value,max_chars=16000):
    """Preserve candidate pools and numeric evidence; abridge narrative only."""
    original=clean(value)
    if len(json.dumps(original))<=max_chars:return original
    def shorten(v,limit):
        if isinstance(v,str):return v if len(v)<=limit else v[:limit]+" [abridged; full text saved]"
        if isinstance(v,list):return [shorten(x,limit) for x in v]
        if isinstance(v,dict):return {k:shorten(x,limit) for k,x in v.items()}
        return v
    for limit in [1000,600,300,150,80]:
        packed=dict(context_abridged=True,full_context_saved=True,evidence=shorten(original,limit))
        if len(json.dumps(packed))<=max_chars:return packed
    raise RecoverableRoleError("Required evidence packet exceeds prompt allowance; no model call dispatched")


def deliberation_step(root,definition,store,runtime,auth_path,round_number,history,seen,deadline):
    """Prospective protocol; inherited rounds keep their original call schemas."""
    from .deliberation import run_round
    def call(label,role,context):
        return call_role(root,definition,store,runtime,auth_path,round_number,role,context,deadline,label_override=label)
    def register(candidate):
        validate_proposal(candidate)
        existing=store.db.execute("SELECT proposal FROM nodes WHERE id=?",(candidate["id"],)).fetchone()
        if existing:
            if json.loads(existing["proposal"])!=candidate:raise ValueError("Registered deliberation candidate changed")
        else:
            admitted_at=time.time()
            if definition.get('finish_active_owner_approved'):
                from .completion_policy import require_new_admission
                admitted_at=require_new_admission(store,definition)
            store.register(candidate,read(ROOT/"research_search/audit/evaluator_seal.json")["runner_hash"])
            if definition.get('finish_active_owner_approved'):
                store.set('active_comparison',dict(candidate_id=candidate['id'],round=round_number,admitted_at=admitted_at))
            event(root,"proposal_admission",dict(candidate_id=candidate["id"],round=round_number,accepted=True,protocol="deliberation-v1"))
        write(root/"rounds"/("%02d"%round_number)/"PROPOSAL.json",candidate,True)
        return candidate
    def evaluate(candidate):
        register(candidate)
        try:result=evaluate_round(root,store,candidate,round_number,deadline)
        except RecoverableNumericalError as error:
            cancelled=[row["id"] for row in store.db.execute("SELECT id FROM jobs WHERE candidate=? AND status='queued'",(candidate["id"],))]
            store.db.execute("UPDATE jobs SET status='cancelled',error=? WHERE candidate=? AND status='queued'",("Branch quarantined after known failure",candidate["id"]))
            result=dict(candidate=candidate["id"],classification="execution_incomplete",scientific_conclusion="unassessed",error=str(error),cancelled_unattempted_jobs=cancelled)
            event(root,"numerical_branch_quarantined",result)
        write(root/"rounds"/("%02d"%round_number)/"NUMERIC_RESULT.json",result,True)
        return result
    def record(kind,value):
        key=(kind,value.get("round"),value.get("role"),value.get("candidate_id"))
        if (root/"events.jsonl").exists():
            for line in (root/"events.jsonl").read_text().splitlines():
                old=json.loads(line);v=old.get("value",{})
                if not isinstance(v,dict):continue
                if (old.get("kind"),v.get("round"),v.get("role"),v.get("candidate_id"))==key:return
        event(root,kind,value)
    def metered_diagnostic(kind,operation):
        cpu_id="diagnostic-"+uuid.uuid4().hex
        store.reserve_cpu(cpu_id,20)
        began=time.process_time()
        try:return operation()
        finally:
            used=time.process_time()-began
            store.reconcile_cpu(cpu_id,used)
            event(root,"diagnostic_cpu",dict(round=round_number,kind=kind,cpu_seconds=used,model_request=False))
    def packet():
        from .diagnostics import build_evidence_packet
        return metered_diagnostic("evidence_packet",lambda:build_evidence_packet(root,history=history))
    def requests(values):
        from .diagnostics import execute_requests,compact_responses
        return metered_diagnostic("saved_queries",lambda:compact_responses(root,
            execute_requests(root,values,round_number=round_number),round_number=round_number,max_chars=4000))
    def register_specs(candidate_id,spec):
        from .predictions import register_predictions
        return metered_diagnostic("prediction_registration",lambda:register_predictions(root,candidate_id,spec))
    def assess_specs(candidate_id,spec,registration):
        from .predictions import assess_predictions
        return metered_diagnostic("prediction_assessment",lambda:assess_predictions(root,candidate_id,spec,registration=registration))
    from .completion_policy import AdmissionClosed
    try:
        outcome=run_round(root,definition,store,runtime,auth_path,round_number,history,seen,deadline,
            dict(call_role=call,classify_proposal=classify_proposal,register_candidate=register,
                 evaluate_candidate=evaluate,recoverable_role_error=RecoverableRoleError,
                 diagnostic_packet=packet,execute_requests=requests,register_predictions=register_specs,
                 assess_predictions=assess_specs,record_event=record))
    except AdmissionClosed:
        event(root,'admission_closed',dict(round=round_number,new_experiment=False))
        state(root,last_round_outcome='admission_closed',completed_comparisons=store.db.execute('SELECT count(*) FROM results').fetchone()[0])
        return True
    entry=outcome.get("history_entry")
    if entry:history.append(entry)
    candidate=outcome.get("selected")
    result=outcome.get("result")
    if candidate and result:
        previous=store.db.execute("SELECT value FROM results WHERE id=?",(candidate["id"],)).fetchone()
        if previous:
            if json.loads(previous["value"])!=result:raise ValueError("Deliberation saved result changed")
        else:store.result(candidate["id"],result)
        event(root,"result",dict(candidate_id=candidate["id"],tested=True,new_result=True,classification=result.get("classification"),protocol="deliberation-v1"))
        decision=(entry or {}).get("decision",{})
        store.db.execute("UPDATE nodes SET status=? WHERE id=?",("abandoned" if decision.get("decision")=="abandon" or result.get("classification")=="execution_incomplete" else "retained",candidate["id"]))
        if definition.get('finish_active_owner_approved'):store.set('active_comparison',None)
    from .audit import generate_report
    generate_report(root)
    comparisons=store.db.execute('SELECT count(*) FROM results').fetchone()[0]
    event(root,'round_outcome',dict(round=round_number,status=(entry or {}).get('status'),
          numerical_comparison_recorded=result is not None,completed_comparisons=comparisons))
    state(root,completed_comparisons=comparisons,last_round_outcome=(entry or {}).get('status'))
    return bool(outcome.get("stop"))


def add_jobs(root, store, config, candidate):
    definition = read(root/"definition.json")
    tasks = definition["development"]["tasks"]
    identity = read(ROOT/"research_search/audit/evaluator_seal.json")["runner_hash"]
    ids = []
    for seed in SEEDS:
        library = json.loads(gzip.decompress((HERE/"assets"/("seed%d.json.gz"%seed)).read_bytes()))
        for job_id,payload in job_specs(config,seed,library,tasks,identity):
            old = store.db.execute("SELECT * FROM jobs WHERE id=?",(job_id,)).fetchone()
            if old:
                if old["status"] in ["failed","uncertain"]:
                    raise RuntimeError("Failed branch cannot be replayed "+job_id)
            else:
                dependency = payload.get("prior_job")
                if dependency:
                    prior = store.db.execute("SELECT status FROM jobs WHERE id=?",(dependency,)).fetchone()
                    if not prior or prior["status"]!="completed":
                        continue
                    path=Path("/trial/jobs")/dependency/"pretrained.pt"
                    payload["prior_file"]=str(path)
                    payload["prior_sha"]=sha(root/"data/jobs"/dependency/"pretrained.pt")
                    del payload["prior_job"]
                if definition.get("numerical_dispatch_version"):
                    from .parallel import enqueue_once
                    enqueue_once(store,job_id,candidate,payload)
                else:
                    enqueue(store,job_id,candidate,payload)
            ids.append(job_id)
    return ids


def numerical_command(root, image, name, cpu, job_id,dependencies,lease_token=None):
    docker=["docker","--host=unix:///var/run/docker.sock"]
    command=[*docker,"create","--name",name,"--pull=never","--read-only","--network=none",
        "--cap-drop=ALL","--user=65534:65534","--security-opt=no-new-privileges:true",
        "--pids-limit=32","--memory=2g","--memory-swap=2g","--cpus=1",
        "--ulimit=cpu=%d:%d"%(cpu,cpu),"--ipc=none","--tmpfs=/tmp:rw,noexec,nosuid,size=128m",
        "--workdir=/trial"]
    for source,target,readonly in [(root/"source","/workspace",True),
            (root/"data","/trial",False),(root/"fixture/source","/worker",True),
            (root/"fixture/private","/private",True),((root/"fixture/outputs"/lease_token if lease_token else root/"fixture/output"),"/output",False),(Path(dependencies),"/deps",True)]:
        command+=["--mount","type=bind,src=%s,dst=%s%s"%(source,target,",readonly" if readonly else "")]
    return command+[image,"python","-I","-B",WORKER,job_id,str(cpu)]+([lease_token] if lease_token else [])


def run_job(root, definition, store, job, deadline):
    require_linear(json.loads(job["payload"])["config"])
    name="srn-development-"+uuid.uuid4().hex
    lease_token=job.get("_lease_token")
    if lease_token:
        from .parallel import owned
        lease=owned(store,job)
        attempt=lease["cpu_id"];cap=lease["cap"]
        scratch=root/"fixture/outputs"/lease_token
        scratch.mkdir(mode=0o777);scratch.chmod(0o777)
    else:
        remaining_cpu=LIMITS["cpu_seconds"]-store.totals()["cpu_seconds"]-store.totals()["reserved_cpu_seconds"]
        cap=max(1,min(18000,int(remaining_cpu)))
        attempt="numeric-"+uuid.uuid4().hex
        store.reserve_cpu(attempt,cap)
        shared_permissions(root/"data")
    def finished(status,error=None):
        if lease_token:
            from .parallel import complete_owned
            complete_owned(store,job,status,error)
        else:finish(store,job["id"],status,error)
    commands=[]
    def call(args, timeout=60, check=True):
        result=subprocess.run(args,text=True,capture_output=True,timeout=timeout,
                              env={k:os.environ[k] for k in ["PATH","HOME","LANG","DOCKER_CONFIG"] if k in os.environ})
        commands.append(dict(command=args,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
        if check and result.returncode:
            raise RuntimeError("Numerical Docker lifecycle failure")
        return result
    command=numerical_command(root,definition["numerical_image"],name,cap,job["id"],definition["dependencies"],lease_token=lease_token)
    write(root/"numeric_attempts"/attempt/"REQUEST.json",dict(job=job["id"],command=command),True)
    docker=command[:2]
    try:
        cid=call(command).stdout.strip()
        config=json.loads(call([*docker,"inspect",cid]).stdout)[0]
        c,h=config["Config"],config["HostConfig"]
        expected=dict(ReadonlyRootfs=True,NetworkMode="none",Privileged=False,
            PidsLimit=32,Memory=2147483648,MemorySwap=2147483648,NanoCpus=1000000000,
            PidMode="",IpcMode="none",SecurityOpt=["no-new-privileges:true"],
            Ulimits=[dict(Name="cpu",Soft=cap,Hard=cap)],
            Tmpfs={"/tmp":"rw,noexec,nosuid,size=128m"})
        if config["Image"]!=definition["numerical_image"] or c["User"]!="65534:65534" or c.get("Entrypoint") or c["Cmd"]!=["python","-I","-B",WORKER,job["id"],str(cap)]+([lease_token] if lease_token else []) or any(h.get(k)!=v for k,v in expected.items()) or set(h.get("CapDrop") or [])!={"ALL"} or h.get("CapAdd"):
            raise ValueError("Numerical container isolation configuration differs")
        wanted={"/workspace":(str(root/"source"),False),"/trial":(str(root/"data"),True),
            "/worker":(str(root/"fixture/source"),False),"/private":(str(root/"fixture/private"),False),
            "/output":(str(root/"fixture/outputs"/lease_token if lease_token else root/"fixture/output"),True),"/deps":(definition["dependencies"],False)}
        binds=[m for m in config["Mounts"] if m["Type"]!="tmpfs"]
        if len(binds)!=len(wanted) or set(m["Destination"] for m in binds)!=set(wanted):
            raise ValueError("Unexpected numerical container mount")
        for mount in binds:
            if mount["Type"]!="bind" or (mount["Source"],mount["RW"])!=wanted[mount["Destination"]]:
                raise ValueError("Numerical mount protection differs")
        result=call([*docker,"start","--attach",cid],timeout=max(1,deadline-time.time()),check=False)
        receipt=root/"data/worker_receipts"/job["id"]/"RESULT.json"
        if not receipt.is_file():
            raise RuntimeError("Numerical worker produced no receipt")
        actual=read(receipt)
        if lease_token:
            from .parallel import validate_receipt
            validate_receipt(job,actual)
        store.reconcile_cpu(attempt,actual["cpu_seconds"])
        finished("completed" if actual.get("passed") else "failed",actual.get("error"))
        if result.returncode or not actual.get("passed"):
            if can_quarantine_numeric_failure(store,job["id"],actual):
                raise RecoverableNumericalError("Known failed numerical job quarantined without replay: "+job["id"])
            raise RuntimeError("Numerical job failed; preserved "+job["id"])
        if not actual.get("isolation",{}).get("passed"):
            raise RuntimeError("Numerical isolation receipt missing")
        event(root,"job_completed",dict(job=job["id"],cpu_seconds=actual["cpu_seconds"]))
        try:
            from .storage import compact_completed
            compacted={} if lease_token else compact_completed(root,[job["id"]],include_target_states=True)
            if compacted.get("stop_new_work"):
                raise RuntimeError("Storage limit reached after completed job")
        except ImportError:
            raise RuntimeError("Storage accounting module unavailable")
    except BaseException:
        row=store.db.execute("SELECT status FROM jobs WHERE id=?",(job["id"],)).fetchone()
        if row and row["status"]=="running":
            finished("uncertain","Transport or receipt failure; no automatic replay")
        raise
    finally:
        try:
            cleanup=call([*docker,"rm","--force",name],timeout=60,check=False)
            if not cleanup.returncode and lease_token:
                status=store.db.execute("SELECT status FROM jobs WHERE id=?",(job["id"],)).fetchone()[0]
                cpu=store.db.execute("SELECT status FROM cpu WHERE id=?",(attempt,)).fetchone()[0]
                if status in ["completed","failed","paused"] and cpu=="reconciled":
                    from .parallel import release
                    release(store,job,cleanup_verified=True)
            if cleanup.returncode:
                write((root/"numeric_attempts"/attempt/"UNRESOLVED_CLEANUP.json") if lease_token else root/"UNRESOLVED_CLEANUP.json",dict(name=name,job=job["id"]))
                raise RuntimeError("Numerical container cleanup failed")
        finally:
            write(root/"numeric_attempts"/attempt/"DOCKER_COMMANDS.json",commands)


def evaluate_round(root, store, candidate, round_number, deadline):
    if read(root/"definition.json").get("numerical_dispatch_version"):
        from .parallel import evaluate
        return evaluate(root,store,candidate,round_number,deadline)
    # Repeated scheduling only makes newly dependency-ready jobs. Attempted work
    # is never executed again, including failed/uncertain branches.
    while True:
        for name,config in [("matched-control",DEFAULT),(candidate["id"],candidate["config"])]:
            add_jobs(root,store,config,name)
        job=claim(store)
        if job is None:
            break
        state(root,phase="training",active_job=job["id"],round=round_number)
        run_job(root,read(root/"definition.json"),store,job,deadline)
        if time.time()>=deadline:
            raise RuntimeError("48-hour deadline reached")
    return summarize(root,candidate)


def summarize(root,candidate):
    result=dict(candidate=candidate["id"],n_independent_seeds=2,arms={},
                scientific_scope="development only; confirmation, screen and late functional status unassessed")
    definition=read(root/"definition.json")
    for label,config in [("control",DEFAULT),("candidate",candidate["config"])]:
        rows=[];competence=[]
        for seed in SEEDS:
            library=json.loads(gzip.decompress((HERE/"assets"/("seed%d.json.gz"%seed)).read_bytes()))
            for job_id,payload in job_specs(config,seed,library,definition["development"]["tasks"],"unused"):
                folder=root/"data/jobs"/job_id
                if payload["kind"]=="target":
                    rows.append(read(folder/"evaluation.json"))
                elif payload["kind"]=="competence":
                    competence.append(read(folder/"competence.json")["all_practiced_contexts_useful"])
        metrics=["familiar_ce","C_ce","C_accuracy","Mixed_ce","Mixed_accuracy","NoContext_ce","NoContext_accuracy","D_A","D_B","net_A","net_B","A_to_B","B_to_A","sustained_cost"]
        mean={k:sum(float(r[k]) for r in rows)/len(rows) for k in metrics}
        counts={k:sum(bool(r[k]) for r in rows) for k in ["familiar","original_early_phenotype","C_useful","Mixed_useful","NoContext_useful"]}
        counts["joint_four_outcome"]=sum(bool(r["original_early_phenotype"]) and all(float(r[c+"_ce"])<=.5 and int(r[c+"_correct"])>=6 for c in ["A","B","C","Mixed","NoContext"]) for r in rows)
        seed_means={str(seed):{k:sum(float(r[k]) for r in rows if r["seed"]==seed)/4 for k in metrics} for seed in SEEDS}
        from experiments.meta_objective_balance.statistics import interval
        intervals={k:interval([seed_means[str(seed)][k] for seed in SEEDS],SEEDS) for k in metrics}
        result["arms"][label]=dict(cells=len(rows),competence_passed=sum(competence),competence_planned=len(competence),background_adequate=all(competence),means=mean,counts=counts,per_seed_means=seed_means,descriptive_seed_intervals=intervals,per_seed_task=rows)
    result["classification"]="development_only" if all(x["background_adequate"] for x in result["arms"].values()) else "background_inconclusive"
    return clean(result)


def validate_recovery(root):
    marker=read(root/"MIGRATION.json")
    if marker.get("version")!="cloud-development-recovery-v1" or marker.get("owner_authorized") is not True:
        raise ValueError("Owner-authorized recovery marker required")
    predecessor=Path(marker["predecessor"]).resolve()
    if predecessor==root.resolve() or predecessor.is_relative_to(root.resolve()) or root.resolve().is_relative_to(predecessor):
        raise ValueError("Recovery must be separate from its predecessor")
    hashes=marker.get("predecessor_hashes")
    if not isinstance(hashes,dict) or not hashes:
        raise ValueError("Predecessor evidence hashes required")
    for name,digest in hashes.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe predecessor evidence path")
        path=predecessor/name
        if path.is_symlink() or not path.is_file() or sha(path)!=digest:
            raise ValueError("Preserved predecessor evidence changed: "+name)
    current=read(root/"state.json")
    if current.get("started")!=marker["inherited_started"] or current.get("deadline")!=marker["inherited_deadline"]:
        raise ValueError("Saved recovery clock changed")
    if "resume_round" in marker:
        cursor=marker["resume_round"]
        previous_state=read(predecessor/"state.json")
        ceiling=execution_limits(read(root/"definition.json"))[0]
        next_round=(cursor==previous_state.get("round",0)+1 and marker.get("resume_after_completed_round") is True
                    and previous_state.get("status")=="completed"
                    and previous_state.get("round")==execution_limits(read(predecessor/"definition.json"))[0])
        if marker.get('resume_from_last_evaluated_round') is not None:
            from .reply_recovery import validate_scientific_cursor
            next_round=validate_scientific_cursor(predecessor,cursor,marker)
        if type(cursor) is not int or not 1<=cursor<=ceiling or (cursor!=previous_state.get("round") and not next_round):
            raise ValueError("Recovery cursor must match the preserved stopped round")
    if time.time()>=marker["inherited_deadline"]:
        definition=read(root/'definition.json')
        active=marker.get('finish_active_comparison')
        if not (definition.get('finish_active_owner_approved') is True and active
                and active.get('admitted_at',marker['inherited_deadline'])<marker['inherited_deadline']
                and time.time()<marker['inherited_deadline']+definition.get('finish_active_grace_seconds',0)):
            raise ValueError("Original inherited48h deadline expired")
    return marker


def run(out,auth_file,recover_authorized=False):
    root=Path(out).resolve()
    definition=read(root/"definition.json")
    if definition.get("experiment_protocol")=="open-research-v1":
        if recover_authorized:raise ValueError("Open protocol does not migrate legacy campaigns")
        from experiments.cloud_open_research_v1.manager import run as open_run
        return open_run(root,auth_file)
    from .research_contract import role_policy
    role_policy(definition,"configuration_validation")
    max_rounds,_,_=execution_limits(definition)
    from .completion_policy import validated_limits
    validated_limits(definition,LIMITS)
    if definition["version"]!="cloud-development-search-v1":
        raise ValueError("Campaign definition differs")
    migration=None
    if (root/"MIGRATION.json").exists():
        if not recover_authorized:
            raise ValueError("Recovery requires explicit --recover-authorized")
        migration=validate_recovery(root)
    elif recover_authorized:
        raise ValueError("No authorized recovery marker")
    runtime=read(definition["runtime"])
    if sha(definition["runtime"])!=definition["runtime_sha256"]:
        raise ValueError("Runtime changed")
    for name,digest in definition["controller_hashes"].items():
        if sha(ROOT/name)!=digest:
            raise ValueError("Prepared controller code changed "+name)
    auth_path=Path(auth_file).resolve()
    auth_bytes(auth_path.read_bytes())
    original_injected_auth=Path("/home/agent/.codex/auth.json")
    auth_hash=sha(original_injected_auth) if original_injected_auth.exists() else None
    from .percentage_budget import open_usage_store
    store=open_usage_store(root/"data",definition)
    from .parallel import validate as validate_dispatch
    validate_dispatch(store,definition)
    admission_deadline=store.get("started")+LIMITS["wall_seconds"]
    deadline=admission_deadline+definition.get('finish_active_grace_seconds',0)
    if migration and (store.get("started")!=migration["inherited_started"] or admission_deadline!=migration["inherited_deadline"]):
        store.close()
        raise ValueError("Recovery ledger clock differs from original")
    heartbeat_stop=threading.Event()
    def heartbeat():
        while not heartbeat_stop.wait(20):
            write(root/"HEARTBEAT.json",dict(at=time.time(),pid=os.getpid(),deadline=admission_deadline,completion_deadline=deadline))
            if definition.get("communication_enabled"):
                try:
                    from .messaging import write_progress_report
                    write_progress_report(root)
                except Exception as error:
                    write(root/"INTERIM_REPORT_ERROR.json",dict(at=time.time(),type=type(error).__name__))
    heartbeat_thread=threading.Thread(target=heartbeat,daemon=True)
    heartbeat_thread.start()
    with worker_lock(root/"dispatcher"):
        try:
            current_state=read(root/"state.json")
            if current_state.get("status") not in ["ready","running"]:
                if not migration or store.get("status")!="running":
                    raise RuntimeError("Run is terminal or requires explicit adjudication")
            if migration:
                event(root,"authorized_recovery_started",dict(
                    inherited_started=migration["inherited_started"],
                    inherited_deadline=migration["inherited_deadline"],
                    predecessor=migration["predecessor"],
                    new_role_model=definition.get("new_role_model"),
                    new_role_thinking=definition.get("new_role_thinking")))
                state(root,status="running",phase="recovering_saved_work",error=None)
            if definition.get('finish_active_owner_approved'):
                state(root,deadline=admission_deadline,admission_deadline=admission_deadline,completion_deadline=deadline,
                      finish_active_grace_seconds=definition['finish_active_grace_seconds'])
            seen=set()
            history=[dict(status="completed_background_inconclusive",
                hypothesis="prior-cue-coverage",intervention="prior.cue_rotation false versus true",
                independent_seeds=2,tasks_per_seed=4,prior_episodes=1920,
                competence_passed=dict(control=0,candidate=0),joint_four_outcome=dict(control=0,candidate=0),
                evidence="Published native trial at94e68ca; exact unchanged defaults/fullP2; do not propose cue_rotation again",
                mechanism_status="inconclusive; inadequate background competence",
                source_files={n:sha(ROOT/"artifacts/cloud-native-trial-v1"/n) for n in ["RESULT.json","background_competence.json"]})]
            tested_rotation=copy.deepcopy(DEFAULT)
            tested_rotation["prior"]["cue_rotation"]=True
            seen.add(fingerprint(tested_rotation))
            resume_round=migration.get("resume_round",1) if migration else 1
            if resume_round>1:
                from .continuation import restore_saved_rounds
                restored=restore_saved_rounds(root,resume_round,max_rounds=max_rounds)
                history.extend(restored["history"])
                seen.update(restored["seen"])
            for round_number in range(resume_round,max_rounds+1):
                from .storage import measure_storage
                measured=measure_storage(root)
                if measured["stop_new_work"]:
                    raise RuntimeError("Storage admission stopped: "+str(measured["reasons"]))
                active=store.get('active_comparison') if definition.get('finish_active_owner_approved') else None
                finishing=(active and active.get('round')==round_number and active.get('admitted_at',admission_deadline)<admission_deadline and time.time()<deadline)
                if (root/"STOP_REQUESTED").exists() or time.time()>=deadline or time.time()>=admission_deadline and not finishing:
                    break
                if definition.get("deliberation_start_round") and round_number>=definition["deliberation_start_round"]:
                    if deliberation_step(root,definition,store,runtime,auth_path,round_number,history,seen,deadline):break
                    continue
                proposals={}
                issues={}
                for role in ["initialization","learning"]:
                    try:
                        reply=call_role(root,definition,store,runtime,auth_path,round_number,role,history,deadline)
                    except RecoverableRoleError as error:
                        issues[role]=dict(status="rejected_output",reason=str(error))
                        continue
                    assessment=classify_proposal(reply)
                    if assessment["status"]!="eligible":
                        issues[role]=assessment
                        write(root/"rounds"/("%02d"%round_number)/(role+"_ASSESSMENT.json"),assessment,True)
                        event(root,"proposal_unavailable",dict(role=role,round=round_number,**assessment))
                        continue
                    proposals[role]=assessment["proposal"]
                    write(root/"rounds"/("%02d"%round_number)/(role+"_PROPOSAL.json"),reply,True)
                    event(root,"proposal",dict(candidate_id=reply["id"],role=role,round=round_number,status="proposed"))
                candidate=None
                recovery_reason=None
                if proposals:
                    selection_context=dict(proposals)
                    if issues:selection_context["_recoverable_errors"]=issues
                    try:
                        selection=call_role(root,definition,store,runtime,auth_path,round_number,"coordinator_select",selection_context,deadline)
                    except RecoverableRoleError as error:
                        recovery_reason=str(error)
                    else:
                        try:candidate=resolve_selection(selection,proposals)
                        except ValueError as error:recovery_reason=str(error)
                else:
                    recovery_reason="No eligible proposals in this round"
                if recovery_reason:
                    feedback=dict(proposals=proposals,issues=issues,error=recovery_reason,
                                  instruction="Select an eligible proposal, or adjust next-round instructions. Do not retry an attempted role or training job.")
                    try:
                        recovery=call_role(root,definition,store,runtime,auth_path,round_number,"coordinator_recovery",feedback,deadline)
                    except RecoverableRoleError as error:
                        remember_round(root,round_number,history,dict(status="recoverable_round_failure",feedback=feedback,reason=str(error)))
                        continue
                    write(root/"rounds"/("%02d"%round_number)/"RECOVERY.json",recovery,True)
                    event(root,"coordinator_recovery",dict(round=round_number,**recovery))
                    if recovery["action"]=="stop":break
                    if recovery["action"]=="continue":
                        try:candidate=resolve_selection(recovery,proposals);selection=recovery
                        except ValueError:
                            candidate=None
                    if candidate is None:
                        remember_round(root,round_number,history,dict(status="recoverable_round_failure",feedback=feedback,decision=recovery))
                        continue
                signature=fingerprint(candidate["config"])
                if signature in seen:
                    event(root,"duplicate_proposal",dict(candidate_id=candidate["id"],round=round_number))
                    history.append(dict(proposal=candidate,selection=selection,status="duplicate_known_configuration_no_new_training",instruction="Choose a different single registered mechanism"))
                    continue
                seen.add(signature)
                candidate["id"]="round-%02d-%s"%(round_number,selection["selected"])
                try:
                    critic=call_role(root,definition,store,runtime,auth_path,round_number,"proposal_critic",dict(candidate=candidate,selection=selection),deadline)
                except RecoverableRoleError as error:
                    remember_round(root,round_number,history,dict(proposal=candidate,status="critic_output_unavailable",error=str(error)),[candidate["config"]])
                    continue
                write(root/"rounds"/("%02d"%round_number)/"PROPOSAL.json",candidate,True)
                event(root,"proposal_admission",dict(candidate_id=candidate["id"],round=round_number,accepted=critic["accept"]))
                if not critic["accept"]:
                    history.append(dict(proposal=candidate,critic=critic,status="rejected_before_compute"))
                    continue
                existing=store.db.execute("SELECT proposal FROM nodes WHERE id=?",(candidate["id"],)).fetchone()
                if existing:
                    if json.loads(existing["proposal"])!=candidate:
                        raise ValueError("Existing candidate definition changed")
                else:
                    store.register(candidate,read(ROOT/"research_search/audit/evaluator_seal.json")["runner_hash"])
                try:
                    result=evaluate_round(root,store,candidate,round_number,deadline)
                except RecoverableNumericalError as error:
                    cancelled=[row["id"] for row in store.db.execute("SELECT id FROM jobs WHERE candidate=? AND status='queued'",(candidate["id"],))]
                    store.db.execute("UPDATE jobs SET status='cancelled',error=? WHERE candidate=? AND status='queued'",("Branch quarantined after known failure",candidate["id"]))
                    result=dict(candidate=candidate["id"],classification="execution_incomplete",scientific_conclusion="unassessed",error=str(error),cancelled_unattempted_jobs=cancelled)
                    event(root,"numerical_branch_quarantined",result)
                saved_result=store.db.execute("SELECT value FROM results WHERE id=?",(candidate["id"],)).fetchone()
                if saved_result:
                    if json.loads(saved_result["value"])!=result:
                        raise ValueError("Saved numerical outcome changed across recovery")
                else:
                    store.result(candidate["id"],result)
                write(root/"rounds"/("%02d"%round_number)/"RESULT.json",result,True)
                event(root,"result",dict(candidate_id=candidate["id"],tested=True,new_result=True,classification=result["classification"]))
                try:
                    criticism=call_role(root,definition,store,runtime,auth_path,round_number,"result_critic",dict(proposal=candidate,result=result),deadline)
                except RecoverableRoleError as error:
                    criticism=dict(status="unavailable",error=str(error),instruction="Do not promote without critique; adjust next round")
                write(root/"rounds"/("%02d"%round_number)/"CRITIC_ASSESSMENT.json",criticism,True)
                try:
                    decision=call_role(root,definition,store,runtime,auth_path,round_number,"coordinator_decision",dict(proposal=candidate,result=result,critic=criticism),deadline)
                except RecoverableRoleError as error:
                    decision=dict(decision="revise",reason="Coordinator output unavailable; preserve result without promotion: "+str(error),next_hypothesis="Review saved result and errors before selecting a new registered mechanism")
                history.append(dict(proposal=candidate,result=result,criticism=criticism,decision=decision))
                write(root/"rounds"/("%02d"%round_number)/"DECISION.json",decision,True)
                event(root,"decision",dict(candidate_id=candidate["id"],decision=decision["decision"],revision=decision["decision"]=="revise",reversal=False))
                from .audit import generate_report
                generate_report(root)
                store.db.execute("UPDATE nodes SET status=? WHERE id=?",
                                 ("abandoned" if decision["decision"]=="abandon" or result.get("classification")=="execution_incomplete" else "retained",candidate["id"]))
                if decision["decision"]=="stop":
                    break
            store.control("stopped")
            state(root,status="completed",phase="stopped",active_job=None,totals=store.totals())
        except BaseException as error:
            event(root,"stopped_on_error",dict(type=type(error).__name__,message=str(error)))
            store.control("stopped")
            state(root,status="stopped",phase="failed_or_budget_stop",error=str(error),totals=store.totals())
            raise
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=1)
            if auth_hash is not None and sha(original_injected_auth)!=auth_hash:
                state(root,status="stopped",error="Original injected authentication changed")
            store.close()
            from .audit import generate_report
            generate_report(root)
    return read(root/"state.json")


def import_archive(root, store, archive_root):
    """Import exact completed native branches, with old work separately accounted."""
    import sqlite3
    import zipfile
    expected_zip="258bc7f21ac5861b878d9247bca6f4497e7283430386c78b3a29e51915369a81"
    archive_root=Path(archive_root)
    manifest=read(archive_root/"FILES.json")
    if manifest.get("zip_sha256")!=expected_zip:
        raise ValueError("Unregistered prior-results archive")
    provenance=root/"imported_evidence"
    provenance.mkdir()
    archive=provenance/"results.zip"
    with archive.open("xb") as output:
        for part in sorted(archive_root.glob("results.zip.part-*")):
            with part.open("rb") as source:
                shutil.copyfileobj(source,output)
    if sha(archive)!=expected_zip:
        raise ValueError("Prior-results archive checksum mismatch")
    records=[]
    with zipfile.ZipFile(archive) as zipped:
        if len(zipped.namelist())!=len(manifest["files"]) or set(zipped.namelist())!=set(manifest["files"]):
            raise ValueError("Archive file coverage differs")
        for name,digest in manifest["files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unsafe imported path")
            with zipped.open(name) as source:
                actual=hashlib.file_digest(source,"sha256").hexdigest()
            if actual!=digest:
                raise ValueError("Imported evidence differs "+name)
        db=provenance/"campaign.sqlite"
        db.write_bytes(zipped.read("campaign.sqlite"))
        old=sqlite3.connect("file:"+str(db)+"?mode=ro&immutable=1",uri=True)
        old.row_factory=sqlite3.Row
        try:
            old_jobs=[dict(row) for row in old.execute("SELECT * FROM jobs")]
            if len(old_jobs)!=32 or any(row["status"]!="completed" for row in old_jobs):
                raise ValueError("Prior archive has incomplete branches")
            if old.execute("SELECT count(*) FROM steps WHERE status!='completed'").fetchone()[0]:
                raise ValueError("Prior archive has uncertain optimizer work")
            definition=read(root/"definition.json")
            identity=read(ROOT/"research_search/audit/evaluator_seal.json")["runner_hash"]
            rotation=copy.deepcopy(DEFAULT)
            rotation["prior"]["cue_rotation"]=True
            for config in [DEFAULT,rotation]:
                for seed in SEEDS:
                    library=json.loads(gzip.decompress((HERE/"assets"/("seed%d.json.gz"%seed)).read_bytes()))
                    specs=job_specs(config,seed,library,definition["development"]["tasks"],identity)
                    prior_alias=specs[0][0]
                    for alias,payload in specs:
                        matches=[]
                        for job in old_jobs:
                            original=json.loads(job["payload"])
                            if original["kind"]!=payload["kind"] or original["seed"]!=seed or original["config"]!=config or original["identity"]!=identity:
                                continue
                            if payload["kind"]=="target" and original["task"]!=payload["task"]:
                                continue
                            if payload["kind"] in ["prior","competence"] and original["tasks"]!=payload["tasks"]:
                                continue
                            matches.append(job)
                        if len(matches)!=1:
                            raise ValueError("Exact prior cache identity unavailable "+alias)
                        job=matches[0]
                        prefix="jobs/"+job["id"]+"/"
                        files={n:h for n,h in manifest["files"].items() if n.startswith(prefix)}
                        if not files:
                            raise ValueError("Imported completed branch has no files")
                        if payload["kind"]=="target":
                            result=read_archive_json(zipped,prefix+"complete.json")
                        else:
                            result=read_archive_json(zipped,prefix+"prior_complete.json")
                        if result.get("passed") is not True:
                            raise ValueError("Imported completion receipt failed")
                        destination=root/"data/jobs"/alias
                        destination.mkdir(parents=True)
                        mapped={}
                        for name,digest in files.items():
                            target=destination/Path(name).relative_to(prefix.rstrip("/"))
                            target.parent.mkdir(parents=True,exist_ok=True)
                            target.write_bytes(zipped.read(name))
                            mapped[str(target.relative_to(root/"data"))]=digest
                        if payload.get("prior_job"):
                            prior_path=root/"data/jobs"/prior_alias/"pretrained.pt"
                            payload.pop("prior_job")
                            payload.update(prior_file="/trial/jobs/"+prior_alias+"/pretrained.pt",prior_sha=sha(prior_path))
                        store.db.execute("INSERT INTO jobs VALUES(?,?,?,'completed',NULL,NULL)",
                            (alias,"imported-native-trial",json.dumps(payload)))
                        attempts=old.execute("SELECT count(*) FROM steps WHERE job=?",(job["id"],)).fetchone()[0]
                        records.append(dict(job=alias,original_job=job["id"],kind=payload["kind"],
                            original_optimizer_attempts=attempts,new_optimizer_attempts=0,
                            files=mapped,config_fingerprint=fingerprint(config),seed=seed))
        finally:
            old.close()
    write(root/"IMPORTED_CACHE.json",dict(zip_sha256=expected_zip,jobs=records,
        original_optimizer_attempts=sum(r["original_optimizer_attempts"] for r in records),
        new_optimizer_attempts=0),True)
    event(root,"archive_imported",dict(jobs=len(records),new_optimizer_attempts=0))
    # Exact extraction is verified above. Keep manifests and original read-only
    # SQLite evidence; split source archive already remains in the repository.
    archive.unlink()
    shared_permissions(root/"data")
    from .storage import compact_completed
    compact_completed(root,[r["job"] for r in records],include_target_states=True)
    return records


def read_archive_json(archive, name):
    return json.loads(archive.read(name))
