"""Restore prior-round context without replaying completed research work."""
import copy
from pathlib import Path

from research_search.common import fingerprint, read
from experiments.cloud_native_trial_v1.control import DEFAULT


def restore_saved_rounds(root, current_round, *,max_rounds=24):
    root=Path(root)
    if type(max_rounds) is not int or not 1<=max_rounds<=300 or type(current_round) is not int or not 1<=current_round<=max_rounds:
        raise ValueError("Invalid saved round cursor")
    rotation=copy.deepcopy(DEFAULT)
    rotation["prior"]["cue_rotation"]=True
    known={fingerprint(DEFAULT),fingerprint(rotation)}
    seen=set()
    history=[]
    for number in range(1,current_round):
        directory=root/"rounds"/("%02d"%number)
        continuation=directory/"CONTINUATION.json"
        if continuation.is_file():
            saved=read(continuation)
            entry=saved.get("history_entry")
            configs=saved.get("seen_configs")
            if not isinstance(entry,dict) or not isinstance(configs,list):
                raise ValueError("Saved continuation requires structured history and configuration list")
            from .controller import candidate_validation
            for config in configs:
                candidate_validation(config)
                signature=fingerprint(config)
                seen.add(signature)
                known.add(signature)
            history.append(entry)
            continue
        proposal_path=directory/"PROPOSAL.json"
        result_path=directory/"RESULT.json"
        decision_path=directory/"DECISION.json"
        critic_path=root/"replies"/("round-%02d-result_critic.json"%number)
        if not critic_path.is_file():
            critic_path=directory/"CRITIC_ASSESSMENT.json"
        if all(p.is_file() for p in [proposal_path,result_path,decision_path,critic_path]):
            proposal=read(proposal_path)
            result=read(result_path)
            criticism=read(critic_path)
            decision=read(decision_path)
            if result.get("candidate")!=proposal.get("id"):
                raise ValueError("Saved round outcome belongs to another proposal")
            if decision.get("decision")=="stop":
                raise ValueError("A prior PI decision stopped this run")
            signature=fingerprint(proposal["config"])
            seen.add(signature)
            known.add(signature)
            history.append(dict(proposal=proposal,result=result,
                                criticism=criticism,decision=decision))
            continue
        if proposal_path.is_file():
            critic_path=root/"replies"/("round-%02d-proposal_critic.json"%number)
            if not critic_path.is_file():
                raise ValueError("Prior round has no completed proposal critic")
            proposal=read(proposal_path)
            critic=read(critic_path)
            if critic.get("accept") is not False:
                raise ValueError("Prior accepted round has no complete saved outcome")
            signature=fingerprint(proposal["config"])
            seen.add(signature)
            known.add(signature)
            history.append(dict(proposal=proposal,critic=critic,status="rejected_before_compute"))
            continue
        selection_path=root/"replies"/("round-%02d-coordinator_select.json"%number)
        if not selection_path.is_file():
            raise ValueError("Prior round is incomplete; cannot skip its cursor")
        selection=read(selection_path)
        selected=selection.get("selected")
        if selected not in ["initialization","learning"]:
            raise ValueError("Prior round selection is unavailable")
        candidate_path=directory/(selected+"_PROPOSAL.json")
        if not candidate_path.is_file():
            raise ValueError("Selected saved proposal is absent")
        candidate=read(candidate_path)
        signature=fingerprint(candidate["config"])
        if signature not in known:
            raise ValueError("Unfinished prior round is not a known duplicate")
        history.append(dict(proposal=candidate,selection=selection,
            status="duplicate_known_configuration_no_new_training",
            instruction="Choose a different single registered mechanism"))
    return dict(history=history,seen=seen)
