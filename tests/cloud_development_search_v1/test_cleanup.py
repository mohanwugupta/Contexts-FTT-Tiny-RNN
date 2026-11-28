from unittest.mock import Mock,patch
from experiments.cloud_development_search_v1.numerical_worker import make_outputs_readable

def test_host_owned_root_is_skipped_while_worker_files_are_adjusted():
    root=Mock()
    root.is_symlink.return_value=False
    root.stat.return_value.st_uid=1000
    child=Mock()
    child.is_symlink.return_value=False
    child.stat.return_value.st_uid=65534
    child.is_dir.return_value=False
    root.rglob.return_value=[child]
    with patch('os.geteuid',return_value=65534):
        make_outputs_readable(root)
    root.chmod.assert_not_called()
    child.chmod.assert_called_once_with(0o666)

def test_live_role_command_pins_model_and_reasoning():
    from experiments.cloud_role_runner_v1.contract import codex_argv
    args=codex_argv('exec')
    assert 'model="gpt-6.1-sol"' in args
    assert 'model_reasoning_effort="medium"' in args


def test_existing_host_owned_receipt_is_written_without_chmod():
    from experiments.cloud_development_search_v1.numerical_worker import write_result_receipt
    receipt=Mock()
    receipt.stat.return_value.st_uid=1000
    with patch('os.geteuid',return_value=65534):
        write_result_receipt(receipt,{'passed':True})
    receipt.write_text.assert_called_once()
    receipt.chmod.assert_not_called()


def test_controller_accepts_foreign_owned_already_shared_outputs():
    from experiments.cloud_development_search_v1.controller import shared_permissions
    root=Mock()
    root.is_symlink.return_value=False
    root.stat.return_value.st_uid=65534
    root.stat.return_value.st_mode=0o40777
    root.is_dir.return_value=True
    root.rglob.return_value=[]
    with patch('os.geteuid',return_value=1000):
        shared_permissions(root)
    root.chmod.assert_not_called()
