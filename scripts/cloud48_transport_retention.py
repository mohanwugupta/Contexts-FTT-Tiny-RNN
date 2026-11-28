#!/usr/bin/env python3
"""Supplemental duplicate CLI retention policy, outside immutable run source.

Only terminal, resource-removed transport staging copies are replaced by a
durable reference to the unchanged accepted runtime binary. Science, requests,
receipts and all other transport artifacts remain untouched.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import time


def real(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError('Symlink or path escape refused ' + str(path))
    return path


def regular(path):
    real(path)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError('Regular file required')


def sha(path):
    regular(path)
    value = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def signature(path):
    info = path.lstat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read(path):
    regular(path)
    return json.loads(path.read_text())


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic(path, value, readonly=False):
    if path.exists() or path.is_symlink():
        regular(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as output:
            json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
            output.write('\n')
            output.flush()
            os.fchmod(output.fileno(), 0o444 if readonly else 0o600)
            os.fsync(output.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate(run, runtime_path):
    root, runtime_path = real(run), real(runtime_path)
    definition = read(root / 'definition.json')
    if (definition.get('version') != 'cloud-development-search-v1'
            or definition.get('new_run') is not True
            or definition.get('output_root') != str(root)
            or definition.get('runtime') != str(runtime_path)
            or definition.get('runtime_sha256') != sha(runtime_path)):
        raise ValueError('Registered new run and exact accepted runtime required')
    if not real(root / 'data').is_dir():
        raise ValueError('New run data directory required')
    runtime = read(runtime_path)
    original = real(Path(runtime['source']) / 'codex')
    expected = runtime.get('source_hashes', {}).get('codex')
    if not isinstance(expected, str) or sha(original) != expected:
        raise ValueError('Original accepted runtime binary is missing or changed')
    return root, original, expected


def sweep(root, original, expected):
    # Revalidate the retained source on every sweep before considering removals.
    original_before = signature(original)
    if sha(original) != expected:
        raise ValueError('Original runtime binary changed')
    calls = real(root / 'calls')
    records, skipped, errors = [], [], []
    if not calls.exists():
        return dict(removed=records, skipped=skipped, errors=errors, cleanup_bytes=0)
    for call in sorted(calls.iterdir()):
        if call.is_symlink():
            errors.append(dict(call=call.name, error='symlink_call_refused'))
            continue
        if not call.is_dir():
            continue
        try:
            real(call)
            binary = call / 'stage' / 'source' / 'codex'
            if not binary.exists() and not binary.is_symlink():
                continue
            real(binary)
            receipt_path = call / 'RECEIPT.json'
            if not receipt_path.exists():
                skipped.append(dict(call=call.name, reason='no_terminal_receipt'))
                continue
            receipt = read(receipt_path)
            if receipt.get('resources_removed') is not True:
                skipped.append(dict(call=call.name, reason='resources_not_removed'))
                continue
            receipt_before, binary_before = signature(receipt_path), signature(binary)
            if sha(binary) != expected:
                raise ValueError('Staged binary differs from accepted source')
            reference = dict(version='cloud48-transport-binary-reference-v1',
                supplemental_policy=True, original_path=str(original), sha256=expected,
                staged_path=str(binary.relative_to(root)), cleanup_bytes=binary_before[2],
                source_validated=True, resources_removed=True,
                receipt_sha256=sha(receipt_path), policy='retain_original_runtime_and_all_other_call_artifacts')
            reference_path = call / 'SOURCE_BINARY_REFERENCE.json'
            if reference_path.exists():
                if read(reference_path) != reference:
                    raise ValueError('Existing binary reference differs')
            else:
                atomic(reference_path, reference, readonly=True)
            if read(reference_path) != reference or stat.S_IMODE(reference_path.stat().st_mode) != 0o444:
                raise ValueError('Durable read-only binary reference verification failed')
            if (signature(binary) != binary_before or signature(receipt_path) != receipt_before
                    or signature(original) != original_before
                    or read(receipt_path).get('resources_removed') is not True):
                raise ValueError('Source or terminal artifacts changed before unlink')
            binary.unlink()
            sync_directory(binary.parent)
            records.append(dict(call=call.name, cleanup_bytes=binary_before[2], sha256=expected))
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(dict(call=call.name, error=str(error)))
    return dict(removed=records, skipped=skipped, errors=errors,
                cleanup_bytes=sum(r['cleanup_bytes'] for r in records))


def run(run_path, runtime_path, once=False):
    start, cpu = time.monotonic(), time.process_time()
    root, original, expected = validate(run_path, runtime_path)
    descriptor = os.open(root / '.transport-retention.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt_path = root / 'SIDECAR_RECEIPT.json'
        previous = read(receipt_path) if receipt_path.exists() else {}
        receipt = dict(version='cloud48-transport-retention-v1', supplemental_policy=True,
            original_path=str(original), original_sha256=expected,
            cleanup_bytes=previous.get('cleanup_bytes', 0), removed=previous.get('removed', []),
            errors=previous.get('errors', []), sweeps=previous.get('sweeps', 0),
            previous_cpu_seconds=previous.get('cpu_seconds', 0),
            previous_wall_seconds=previous.get('wall_seconds', 0))
        while True:
            result = sweep(root, original, expected)
            receipt['cleanup_bytes'] += result['cleanup_bytes']
            receipt['removed'].extend(result['removed'])
            receipt['errors'].extend(result['errors'])
            receipt['sweeps'] += 1
            receipt['last_skipped'] = result['skipped']
            receipt['cpu_seconds'] = receipt['previous_cpu_seconds'] + time.process_time() - cpu
            receipt['wall_seconds'] = receipt['previous_wall_seconds'] + time.monotonic() - start
            status = read(root / 'state.json').get('status') if (root / 'state.json').exists() else None
            terminal = status in {'completed', 'stopped', 'failed', 'budget_exhausted', 'manual_checkpoint'}
            receipt['status'] = 'completed' if once or terminal else 'watching'
            atomic(receipt_path, receipt)
            if once or terminal:
                return receipt
            time.sleep(15)
    finally:
        os.close(descriptor)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--once', action='store_true')
    arguments = parser.parse_args()
    result = run(arguments.run, arguments.runtime, arguments.once)
    print(json.dumps(dict(cleanup_bytes=result['cleanup_bytes'], removed=len(result['removed']), errors=len(result['errors']))))
