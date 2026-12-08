# Remaining execution checklist

The current session completed the evidence audit, dataset characterization and cache-only analysis. The following experiments require a separate measurement window. The frozen ranker, original snapshot, policy compiler, parity tolerance and earlier benchmark reports are the reference.

## Measurement setup and resume contract

- [ ] From the release branch, record `git rev-parse HEAD`, OS and hardware, Docker and Compose versions, runnable image manifest and config IDs, container CPU and memory limits, and SHA-256 digests for checkpoint, calibration, signed snapshot manifest, predictions and workload. Validate the signature using the existing serving startup path and keep credentials and private request files local.
- [ ] Reuse `deploy/global/run_benchmarks.py` provisioning and `deploy/global/benchmark.py` hot-reload, request parity and retrieval gates inside a targeted runner. Add explicit environment, policy, concurrency and repeat selectors. Add an atomic per-trial result and index keyed by those selectors plus workload and image digests. Include UTC start and end, monotonic duration, action counts, error and timeout counts, and status. Resume only matching, completed and revalidated trial keys. Treat timing and warm-up as separate intervals.
- [ ] Use a fresh Compose project and ephemeral policy mount for each environment. Wrap the measurement process in `caffeinate -i`, keep the laptop awake on AC, and archive relevant `pmset -g log` entries. Run no simultaneous benchmarks. Verify no sleep or restarts intersect measured intervals. Use absolute score tolerance `2e-5` and the existing invariants for every successful request.

## Full-test request diversity

- [ ] Prepare a new private workload from the current frozen IDs. The preparer verifies the checkpoint, vocabulary, snapshot, cache digest, and labels. For the verified current count, run:

  ```bash
  python -m deploy.global.prepare_benchmark --sample 6455 \
    --output reports/global_release_v1/private/scientific_full_test.json
  ```

- [ ] Verify exactly 6,455 distinct history keys and the workload digest locally. Use `local_direct` and policies `fixed_50`, `fixed_2048`, `budget_30`, and `budget_50`. Start with the existing 16-example quick workload to finish the gate and resume-path checks. Measure one complete repeat at a prespecified worker count of 8 first. Expect 25,820 requests and 6,455 distinct examples. Count warm-up separately. Record any added repeat separately and retain per-policy parity, read/model tokens, logical bytes, linear MACs and retrieval invariant totals.
- [ ] Compare serving quality only after confirming matched IDs and policy behavior. The replay is a diversity and parity experiment on previously used examples.

## Concurrency and offered load

- [ ] Use `local_direct` and the existing 256-example workload for the closed-loop extension. Start with Fixed-50 and Full-2048 and add Budget-30 at the observed knee. Validate a matched 8-worker control against the pinned original configuration. Reuse original 1/4/8 results only where image, limits, workload, client and timing match. Re-run the affected low-concurrency controls if those inputs differ.
- [ ] Pilot 16 and then 32 workers with one repeat, then use three repeats where both settings complete cleanly. Consider 64 only after verifying memory headroom, stability and an unresolved scaling question. Sample host CPU, Docker per-container metrics, Linux process peak RSS and throttling counters with explicit sampling intervals. Record p50/p95/p99, server/stage timing, throughput, timeout rate and CPU/RSS. Record median-of-trial quantiles as such.
- [ ] Derive open-loop rates from the observed plateau. Offer 0.6×, 0.85×, 1.0× and 1.15× the observed saturation throughput for Fixed-50 first. Use a monotonic schedule, fixed inflight limit and queue capacity frozen before recording, a timestamped drop record, and a fixed drain deadline. Distinguish offered, admitted, completed, dropped, deadline-expired and timed-out requests. Report admission queue time, response time and achieved throughput. Stop escalation when the process, CPU limits, memory limit or timeout budget is breached. Report sustained rejection as a result.
- [ ] Run Fixed-50 and Full-2048 separately at the highest stable presaturation rate identified by the pilot. Set the configurable measured duration to 300 seconds by default, excluding warm-up and drain. Report fixed-duration bins for rate, tail latency, saturation, errors and memory.

## Storage scale

- [ ] Inventory free disk and memory first. Use the verified 12,909-history snapshot as 1×. Reserve distinct scratch roots with capacity for each expanded SQLite build and its temporary files. Pilot 2× and add 5× and 10× only if the measured footprint permits.
- [ ] For exact 2×/5×/10× record targets use 25,818/64,545/129,090 histories. Preserve each immutable original record and add deterministic synthetic clones with unique routing keys, original mapped tokens and the same block/Bloom format. Verify the resulting distribution, counts, checksum and signature. Document build time, bytes per object including the metadata index and primary-key tables, and CPU/memory.
- [ ] Measure indexed lookup and serving using both a fixed original working set and a deterministic workload spanning each enlarged keyspace. Keep request count, policies, workers, process state and warm-up matched. Scores from clones only verify parity with their sources. Report any unavailable physical I/O counters explicitly.

## Uncertain Cloud Sensitivity trials

- [ ] Select keys `(environment, workers, repeat, profile)` from [the committed trial windows](../execution_integrity/trial_windows.csv) where `disposition == retained_overlap_uncertain`. Assert all 25 keys are unique and `local_direct`. Match each key to the [corrected result](../cloud_sensitivity/local_direct/trials.csv). Pin the original runnable manifest and use the existing policy revisions, request order, warm-up and 256-example sample.
- [ ] Measure only those keys under the setup above. Expect 6,400 replacement measurements if all 25 pass. Archive originals and replacement metadata. Promote only matching, fully gated, awake replacements and regenerate the affected Cloud aggregates. Keep the other four environments and the earlier 16 replacements intact.

## Future holdout and reporting

- [ ] For a genuinely prospective test, start with an event-identity ledger and prove chronological key membership across the ranker training, validation selection and holdout stages. Exclude all previously seen example IDs and enforce a cutoff after the latest permitted fit/selection event. Validate label semantics and vocabulary mapping before scoring with a frozen configuration. The existing alternative chronological splits and rolling folds contain consumed IDs.
- [ ] For external evaluation, first audit dataset-specific exposure and label definitions, timestamp units, observation windows, vocabulary/OOV behavior and feature availability. Treat adaptation or retraining as a separately approved protocol with a new untouched holdout.
- [ ] Extend the existing dashboard only after results pass the provenance checks. Add Dataset & Scalability and link the unified policy and frontier tables. Separate dataset volume, distinct replay coverage, storage cardinality, closed-loop concurrency and open-loop admission. Retain timing and split-key caveats on all relevant views.
