# Backup/inbox repair

A scientific checkpoint enumerated an active evidence-table inbox packet just before the companion retired it. Hashing the now-missing original pathname raised FileNotFoundError after round84 had committed. The retired payload and interrupted backup survived; the next saved round is85.

The repaired collector holds the existing messaging flock across enumeration and file capture, serializing companion publication/retirement without changing prompts, targets, evaluator, accounting, or experiment strategy. Each file is copied once to a temporary object; its actual captured bytes determine the content hash before atomic publication. Missing unexpected files and corrupt existing objects still fail visibly. This is a file-wise snapshot plus consistent SQLite backup, not a transaction across all research files.

An explicit one-use --resume-repair path checks the original start/deadline, the versioned authorized definition, saved next round, blocked state, reconciled calls and numerical jobs, retained inherited CPU hold and unchanged50/48percentage policy. No completed experiment/role is replayed and no ledger is reconstructed.

Validation: regression RED reproduces absent messaging lock; GREEN includes actual concurrent companion retirement with byte/hash verification.124 deployed controller/baseline/companion tests pass. A wider evidence-table run had2 failures for native query/history functionality deliberately absent from the frozen controller; those features remain unactivated, preserving the deployed research architecture.

Frozen controller source is retained at its original checkout. Companion runtime termination has no saved error/finish receipt; cause remains unknown. Platform suspension can still stop both processes; this patch addresses the verified backup race, not infrastructure uptime guarantees.
