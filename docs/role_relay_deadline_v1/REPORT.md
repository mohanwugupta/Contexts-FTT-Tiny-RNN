# Critic timeout: diagnosis and relay deadline repair

The catalogue restart reached four saved proposals, then its critic produced no final reply or token-usage receipt before the existing inner execution deadline (~595seconds). Containment and worker cleanup passed and CPU was measured. The controller correctly retained unknown token usage and stopped. No numerical work or PI/analysis loop occurred.

## What the evidence establishes

The pinned relay unconditionally closed every CONNECT tunnel after310seconds, while RoleClient allowed600seconds of execution. This is an independently reproducible transport deadline mismatch that can terminate a valid slow response. The original relay receipt contains CPU only: no connection duration, byte counts or closure cause. Therefore we cannot prove that this defect caused this particular timeout or exclude slow model generation, an upstream stall or another network failure.

The critic input was89500bytes versus39800bytes for the successful alternative. Input size alone does not establish a timeout cause. The Code Mode warning appeared in both calls, so it also does not establish the cause. No model, reasoning setting, scientific prompt, token reservation or role order has been changed to conceal these uncertainties.

## Repair

The launcher now passes an absolute monotonic relay deadline bounded by the existing campaign deadline and setup-plus-execution allowance. The parent retains the actual role deadline and tears down the relay afterward. Connections no longer impose an unrelated310second cutoff; neither the model timeout nor campaign clock is extended. There is no retry/reconnection mechanism added by this repair.

Relay receipts retain fixed closure categories, duration and encrypted byte counts, including last transfer offsets and incomplete connections at shutdown. They contain no URLs, headers, credentials, request/response payloads, scientific text or inferred token counts. Optional telemetry is not a substitute for validated usage or isolation/cleanup receipts. Host receipt harvesting whitelists diagnostic fields.

## Validation and limits

221 checks passed across role runner, TLS, catalogue continuation, deterministic analysis, open lifecycle and analysis closure. Tests cover a response after350simulated seconds (past the old310second boundary), shorter campaign deadlines, actual local socket forwarding and safe receipt harvesting. A contained Docker fixture passed isolation, forwarding and cleanup with a96000byte synthetic prompt and no provider/model/numerical calls. Total separately measured fixture CPU1.390680172seconds is retained for future accounting.

A future pinned runtime was prepared at `/workspace/lab-restart-assets/role-runtime-v10-relay-deadline/final/RUNTIME.json` using the same static CLI and immutable image. It has not been deployed into the stopped pilot. Evidence hashes and fixture records are at `/workspace/work/role-relay-deadline-repair-v1/VERIFICATION.json`.

The old critic usage remains UNKNOWN; its32000token reservation is neither spend nor an upper bound. No ledger was reconciled from estimates and no expired pilot was restarted. Live success of this repair remains unverified. A future authorized pilot must use the new pinned runtime and retain complete timeout/usage evidence; another timeout should be classified from the new diagnostics rather than automatically retried.

## Explicit owner restart

Owner accepted the exact historical critic timeout hold and a new30minute attempt. The successor retains all five original call rows, including the unchanged UNKNOWN critic, four exact cached proposal replies and original CPU ceiling. A hash-pinned exception validates the old row, CPU holds and closed isolated timeout evidence before startup and every dispatch. All new unknown usage remains blocking. Generic Store/recovery policies are unchanged; new critic identities use relayfix85. The repaired runtime is used without altering the static CLI, model or scientific prompts. Admission observed79percent with83percent dispatch stop/85percent ceiling; no cumulative reset.
