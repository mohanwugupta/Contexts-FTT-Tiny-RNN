"""Lossless, completed-job-only trace compaction for the new development run.

No checkpoint, result, failed receipt or historical directory is deleted here.
The caller supplies immutable completed job IDs after committing their status.
"""
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile


GIB = 1024 ** 3
BUDGET_BYTES = 10 * GIB
MIN_FREE_BYTES = 5 * GIB
ADMISSION_HEADROOM_BYTES = 64 * 1024 ** 2
CHUNK = 1024 * 1024


def _regular(path):
    mode = path.lstat().st_mode
    if not stat.S_ISREG(mode):
        raise ValueError('Only regular files are allowed ' + str(path))


def _root(directory):
    root = Path(directory).absolute()
    if root.resolve() != root or not root.is_dir():
        raise ValueError('Run root must be a real directory without symlink ancestors')
    return root


def _new_run(directory):
    root = _root(directory)
    marker = root / 'definition.json'
    if not marker.exists():
        raise ValueError('Explicit new development run definition required')
    _regular(marker)
    definition = json.loads(marker.read_text())
    if (definition.get('version') != 'cloud-development-search-v1'
            or definition.get('new_run') is not True
            or definition.get('output_root') != str(root)):
        raise ValueError('Compaction is restricted to the registered new run')
    return root


@contextmanager
def _lock(root):
    fd = os.open(root / '.storage.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def measure_storage(directory):
    """Return JSON-safe size and admission diagnostics without modifying files.

    A one-update emergency reserve must be considered by the controller before
    starting work. This boundary alone cannot predict a future job's output size.
    """
    root = _root(directory)
    size = allocated = files = symlinks = 0
    errors = []
    def scan_error(error):
        errors.append(dict(path=str(error.filename), error=str(error)))
    for current, dirs, names in os.walk(root, followlinks=False, onerror=scan_error):
        for name in list(dirs):
            if (Path(current) / name).is_symlink():
                dirs.remove(name)
                symlinks += 1
        for name in names:
            path = Path(current) / name
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    symlinks += 1
                elif stat.S_ISREG(info.st_mode):
                    size += info.st_size
                    allocated += getattr(info, 'st_blocks', 0) * 512
                    files += 1
            except OSError as ex:
                errors.append(dict(path=str(path.relative_to(root)), error=str(ex)))
    free = shutil.disk_usage(root).free
    reasons = []
    if size + ADMISSION_HEADROOM_BYTES >= BUDGET_BYTES:
        reasons.append('run_storage_budget_near')
    if free <= MIN_FREE_BYTES + ADMISSION_HEADROOM_BYTES:
        reasons.append('minimum_free_disk_near')
    if errors:
        reasons.append('storage_measurement_incomplete')
    return dict(regular_file_bytes=size, allocated_file_bytes=allocated,
                regular_files=files, symlinks_skipped=symlinks, free_bytes=free,
                budget_bytes=BUDGET_BYTES, min_free_bytes=MIN_FREE_BYTES,
                admission_headroom_bytes=ADMISSION_HEADROOM_BYTES,
                stop_new_work=bool(reasons), reasons=reasons, errors=errors)


def _digest(stream):
    value = hashlib.sha256()
    count = 0
    while True:
        chunk = stream.read(CHUNK)
        if not chunk:
            break
        value.update(chunk)
        count += len(chunk)
    return value.hexdigest(), count


def _signature(path):
    info = path.lstat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _compact(path, before_remove=None):
    _regular(path)
    before = _signature(path)
    destination = path.with_name(path.name + '.gz')
    temp = None
    try:
        if destination.exists() or destination.is_symlink():
            _regular(destination)
            with path.open('rb') as original, gzip.open(destination, 'rb') as restored:
                expected, count = _digest(original)
                if _digest(restored) != (expected, count):
                    raise ValueError('Existing gzip differs from the original trace')
        else:
            fd, temp = tempfile.mkstemp(prefix='.prior_practice.', suffix='.tmp', dir=path.parent)
            with os.fdopen(fd, 'wb') as output, path.open('rb') as original:
                expected_hash = hashlib.sha256()
                count = 0
                with gzip.GzipFile(filename='', mode='wb', fileobj=output, mtime=0) as compressed:
                    while True:
                        chunk = original.read(CHUNK)
                        if not chunk:
                            break
                        expected_hash.update(chunk)
                        count += len(chunk)
                        compressed.write(chunk)
                output.flush()
                os.fsync(output.fileno())
                os.fchmod(output.fileno(), stat.S_IMODE(path.stat().st_mode))
            expected = expected_hash.hexdigest()
            with gzip.open(temp, 'rb') as restored:
                if _digest(restored) != (expected, count):
                    raise ValueError('Streamed gzip verification failed')
            if _signature(path) != before:
                raise ValueError('Completed trace changed during compaction')
            # Exclusive publish never overwrites another file, including a link.
            os.link(temp, destination)
            os.unlink(temp)
            temp = None
        with path.open('rb') as original:
            if _digest(original) != (expected, count) or _signature(path) != before:
                raise ValueError('Completed trace changed before original removal')
        compressed_bytes = destination.stat().st_size
        record = dict(path=str(destination), sha256=expected,
                      original_bytes=count, compressed_bytes=compressed_bytes,
                      saved_bytes=count - compressed_bytes,
                      verification='streamed_decompression_sha256')
        if before_remove is not None:
            before_remove(record)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
            path.unlink()
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return record
    finally:
        if temp is not None:
            Path(temp).unlink(missing_ok=True)


def compact_completed(directory, completed_job_ids, *, include_target_states=False):
    """Compress only supplied completed IDs under this new run's jobs directory.

    ``completed_job_ids`` is an explicit caller attestation, never inferred from
    filesystem presence. If a Store database exists, its status must also agree.
    Unknown or active database statuses are skipped. The original is removed
    only after complete streamed decompression and SHA256 equality.
    """
    root = _new_run(directory)
    ids = list(completed_job_ids)
    if any(not isinstance(job, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', job)
           or job in {'.', '..'} for job in ids):
        raise ValueError('Plain job identifiers required')
    compacted, skipped = [], []
    with _lock(root):
        base = root / 'data' if (root / 'data').exists() else root
        jobs = base / 'jobs'
        if base.resolve() != base or jobs.resolve() != jobs:
            raise ValueError('Symlinked job directories are forbidden')
        statuses, kinds = None, {}
        database = base / 'campaign.sqlite'
        if database.exists():
            import sqlite3
            _regular(database)
            with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as db:
                statuses = dict(db.execute('SELECT id,status FROM jobs'))
                if include_target_states:
                    for job_id, payload in db.execute('SELECT id,payload FROM jobs'):
                        try:
                            kinds[job_id] = json.loads(payload).get('kind')
                        except (TypeError, ValueError, AttributeError):
                            pass
        for job in dict.fromkeys(ids):
            folder = jobs / job
            if folder.resolve() != folder:
                raise ValueError('Escaped or symlinked job path')
            if statuses is not None and statuses.get(job) != 'completed':
                skipped.append(dict(job=job, reason='not_verified_completed'))
                continue
            names = ['prior_practice.jsonl']
            if include_target_states and statuses is not None and kinds.get(job) == 'target':
                names.append('states.pt')
            for name in names:
                path = folder / name
                if path.is_symlink():
                    raise ValueError('Symlinked traces or archives are forbidden')
                if not path.exists():
                    skipped.append(dict(job=job, file=name, reason='no_uncompressed_file'))
                    continue
                def publish_catalog(record):
                    record['path'] = str(Path(record['path']).relative_to(root))
                    record['job'] = job
                    catalog_path = root / 'STORAGE_CATALOG.json'
                    catalog = dict(version='cloud-development-storage-catalog-v1', files={})
                    if catalog_path.exists() or catalog_path.is_symlink():
                        _regular(catalog_path)
                        catalog = json.loads(catalog_path.read_text())
                    catalog['files'][record['path']] = record
                    fd, temp = tempfile.mkstemp(prefix='.storage-catalog.', dir=root)
                    try:
                        with os.fdopen(fd, 'w') as output:
                            json.dump(catalog, output, indent=2, sort_keys=True)
                            output.write('\n')
                            output.flush()
                            os.fsync(output.fileno())
                        os.replace(temp, catalog_path)
                        directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
                        try:
                            os.fsync(directory_fd)
                        finally:
                            os.close(directory_fd)
                    finally:
                        Path(temp).unlink(missing_ok=True)
                compacted.append(_compact(path, before_remove=publish_catalog))
    storage = measure_storage(root)
    return dict(compacted=compacted, skipped=skipped, storage=storage,
                stop_new_work=storage['stop_new_work'])
