# Numerical worker import failure: confirmed source permissions regression

The failed pilot did not lack the experiments package. Its three pinned Python files were present and hash-correct under source/experiments/worker_isolation_preflight_v1. The container imports them from the read-only /baseline mount before generated scientific code or the isolation probe runs.

The original30minute donor had source directories0755 and files0644. The first owner successor and all later copies had directories0700 and files0600. clone_history used mkdir and shutil.copyfile under restrictive umask0077, which retained content but not access modes. The worker runs as UID/GID65534; it cannot traverse that baseline. Python consequently reports ModuleNotFoundError: No module named experiments. Earlier wording that a trusted module was missing was incomplete: the files were inaccessible.

## Reproduction

The exact immutable numerical image and UID65534 reproduced ModuleNotFoundError against the ORIGINAL read-only baseline. A separate copy with readable public-source modes imported both probe and verify_checks successfully with identical SHA256 hashes. No original files or permissions were changed. A subsequent full numerical-worker fixture passed all isolation checks and ran a trivial return-only program. It performed no training, model call or neural rescore. Records are outside scientific roots at /workspace/work/worker-source-permissions-repair-v1/{REPRODUCTION,WORKER_FIXTURE}.json.

## Fix and validation

Future successor copies validate every explicitly pinned source file before changing permissions. Only those files become0644 and their directories within source become0755. Run roots, private state, metadata and unpinned files remain restricted. Source bytes do not change. Symlinks, escaped paths and altered hashes are rejected. Manifest validation now checks pinned worker readability/traversability before launch, preventing model calls from being spent before this failure is discovered.

132 checks passed, including actual successor copying under restrictive umask, unchanged private modes, altered/escaped pin rejection and prelaunch permission failure. The exact-image import fixture plus full contained worker execution passed. This addresses the worker import error, not the separate round2 critic timeout. The stopped pilot/ledgers/unknown usage remain unchanged; no live restart has been performed by this repair.
