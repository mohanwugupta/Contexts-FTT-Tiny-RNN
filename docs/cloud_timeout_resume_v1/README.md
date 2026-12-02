# Owner-directed continuation after the round421 timeout

The critic reached its600-second execution allowance, cleanup succeeded, and a saved ISOLATION.json passed. No PROCESS.json or model events were saved, so actual tokens and agent CPU remain unknown. This is not the earlier pre-start setup failure and cannot be reconciled to zero.

The owner explicitly requested restart. A narrow TIMEOUT_RECOVERY_ACK records the exact unknown call row and every unreconciled CPU row, plus receipt/command/isolation/request hashes and original clock. Those rows remain unchanged:32000estimated tokens stay reserved with total/cached unknown, and all CPU holds stay reserved. The estimate is not a guaranteed upper bound. Fresh provider quota reads remain authoritative under the unchanged50percent weekly ceiling/48percent dispatch stop and cumulative caps. No automatic model retry or general bypass of unknown usage was added. New or changed unknown call/CPU holds invalidate this acknowledgement and require inspection.

The interrupted round421 is preserved separately as INTERRUPTED.json with no fabricated scientific outcome; the cursor advances to422 without replaying the unavailable critic. Completed neural experiments, evaluations, programs, prior calls and the same runtime/CLI/image/dependencies/auth source are retained. No training/model attempt occurred in offline tests. Existing admission1796351144.680968 and completion grace1796352044.680968 are not reset. The runtime checks the original deadline and quota before future roles.

TIMEOUT_RECOVERY_ACK.json is included in durable backups and a research snapshot. Activation compares call/CPU/job/program table hashes before/after: no row in those tables is reconstructed, released, zeroed or overwritten. Only control metadata, the continuation record and source pins change. ACTIVATION/LIVE_VERIFICATION receipts document the separate actual restart.

Tests cover exact preserved unknown rows/reservations and clock, rejection of additional unknown calls, changed CPU holds, missing cleanup and expired deadline, plus all existing open/controller/role-runtime/logging/target/four-worker/speed regressions. This continuation does not recover the missing response or establish actual usage. An additional unknown execution failure still pauses safely.

GREEN.log:342passed,10skipped,14warnings in46.66seconds. RED.log preserves the initial missing-implementation failures.
