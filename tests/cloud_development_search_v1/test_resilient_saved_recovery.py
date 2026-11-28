import copy
import json
from pathlib import Path
import tempfile
import unittest

from research_search.common import fingerprint,write
from experiments.cloud_development_search_v1.controller import DEFAULT
from experiments.cloud_development_search_v1.continuation import restore_saved_rounds


class SavedRoundRestoration(unittest.TestCase):
    def write_completed(self,root):
        config=copy.deepcopy(DEFAULT)
        config['target']['readout_initial_multiplier']=.5
        proposal=dict(id='round-01-learning',config=config,hypothesis='h',prediction='p',alternative='a')
        result=dict(candidate='round-01-learning',classification='background_inconclusive')
        criticism=dict(failed_prediction='p',explanations=['a','b'],recommendation='retain')
        decision=dict(decision='retain',reason='inconclusive',next_hypothesis='centering')
        folder=root/'rounds/01'
        write(folder/'PROPOSAL.json',proposal)
        write(folder/'RESULT.json',result)
        write(folder/'DECISION.json',decision)
        write(root/'replies/round-01-result_critic.json',criticism)
        return dict(proposal=proposal,result=result,criticism=criticism,decision=decision)

    def test_completed_round_restores_without_mutating_saved_result(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            expected=self.write_completed(root)
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            restored=restore_saved_rounds(root,2)
            self.assertEqual(restored['history'],[expected])
            self.assertEqual(restored['seen'],{fingerprint(expected['proposal']['config'])})
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_duplicate_round_restores_original_history_entry(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            first=self.write_completed(root)
            candidate=copy.deepcopy(first['proposal'])
            candidate['id']='learning-known-readout'
            other=copy.deepcopy(candidate)
            other['id']='initialization-other'
            selection=dict(selected='learning',reason='compare')
            write(root/'rounds/02/learning_PROPOSAL.json',candidate)
            write(root/'rounds/02/initialization_PROPOSAL.json',other)
            write(root/'replies/round-02-coordinator_select.json',selection)
            restored=restore_saved_rounds(root,3)
            self.assertEqual(restored['history'][1],dict(proposal=candidate,selection=selection,
                status='duplicate_known_configuration_no_new_training',
                instruction='Choose a different single registered mechanism'))

    def test_incomplete_prior_round_blocks_cursor_skip(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                restore_saved_rounds(Path(temp),2)

    def test_current_round_three_matches_saved_initialization_context(self):
        source=Path('/workspace/work/cloud48-run-recovery-v4')
        packet=source/'calls/round-03-initialization-request.json'
        if not packet.is_file():
            self.skipTest('Saved round3 unavailable')
        expected=json.loads(packet.read_text())['context']
        restored=restore_saved_rounds(source,3)
        self.assertEqual(restored['history'],expected[1:])
        self.assertEqual(len(restored['history']),2)


if __name__=='__main__':unittest.main()

class SoftRoundRestoration(unittest.TestCase):
    write_completed=SavedRoundRestoration.write_completed

    def test_soft_round_continuation_restores_saved_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            config=copy.deepcopy(DEFAULT)
            config['model']['centered']=True
            entry=dict(status='recoverable_round_failure',feedback={'reason':'no eligible proposals'},decision={'action':'next_round'})
            write(root/'rounds/01/CONTINUATION.json',dict(history_entry=entry,seen_configs=[config]))
            restored=restore_saved_rounds(root,2)
            self.assertEqual(restored['history'],[entry])
            self.assertEqual(restored['seen'],{fingerprint(config)})

    def test_soft_round_invalid_operator_is_not_added_to_seen(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            config=copy.deepcopy(DEFAULT)
            config['target']['update_rule']='unregistered'
            write(root/'rounds/01/CONTINUATION.json',dict(history_entry={'status':'failed'},seen_configs=[config]))
            with self.assertRaises(ValueError):
                restore_saved_rounds(root,2)

    def test_soft_round_requires_structured_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write(root/'rounds/01/CONTINUATION.json',dict(history_entry='lost',seen_configs=[]))
            with self.assertRaises(ValueError):
                restore_saved_rounds(root,2)

    def test_completed_result_uses_saved_critic_assessment_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            expected=self.write_completed(root)
            (root/'replies/round-01-result_critic.json').unlink()
            fallback=dict(status='unavailable',error='schema rejected',instruction='No promotion')
            write(root/'rounds/01/CRITIC_ASSESSMENT.json',fallback)
            restored=restore_saved_rounds(root,2)
            expected['criticism']=fallback
            self.assertEqual(restored['history'],[expected])
