# Reproduction and remaining research

The accepted evidence is linked from the [scientific report](SCIENTIFIC_EVALUATION.md). Original reports and Cloud rows remain in Git and in the audit archive. The commands below are for reproduction when a new measurement is needed.

## Reproduction checklist

1. Use the native research environment with the verified frozen checkpoint, runtime snapshot, calibration, M5 predictions, M6 cache and original 256-example workload. Compare [canonical hashes](canonical_artifact_hashes.json). Source the existing runtime credentials locally and set GLOBAL_ENV_FILE to the existing Docker environment file. Native telemetry uses psutil.
2. Create the full-test private workload only if it is absent. Keep both workloads out of Git.

   ```bash
   python -m deploy.global.prepare_benchmark --sample 6455 \
     --output reports/global_release_v1/private/scientific_full_test.json
   ```

3. Keep the pinned images locally available. Run one experiment at a time with the Mac awake on AC. The runner atomically records complete trials and skips completed matching keys.

   ```bash
   caffeinate -i python -m scripts.scientific_serving diversity
   caffeinate -i python -m scripts.scientific_serving concurrency
   caffeinate -i python -m scripts.scientific_serving offered_load
   caffeinate -i python -m scripts.scientific_serving sustained --duration 300
   caffeinate -i python -m scripts.scientific_serving offered_limit
   caffeinate -i python -m scripts.scientific_matched global
   caffeinate -i python -m scripts.scientific_matched m4
   caffeinate -i python -m scripts.scientific_matched m5
   caffeinate -i python -m scripts.scientific_storage --scales 1 2 5 10
   ```

   The 25 previously uncertain Cloud keys were completed with the cloud_replacements runner and applied with scientific_integrity against the immutable pre-replacement revision. Preserve the archived originals and both replacement passes. A deliberately new hardware, image or experiment configuration needs a separate result namespace.

4. Generate aggregate tables and figures and run the lightweight checks. The aggregate validator checks measured intervals against the retained macOS power log. Outside that log's coverage, consult the committed integrity verdict and timestamps.

   ```bash
   python -m scripts.scientific_canonical
   python -m scripts.scientific_final
   python -m scripts.scientific_final_figures
   python -m unittest discover -s tests -p 'test_scientific*.py'
   python -m unittest discover -s dashboard/tests -v
   ```

   The cache-only and dataset entrypoints are scientific_policy and scientific_dataset. Recompute those only when their evidence changes.

## Optional follow-up studies

- **Prospective quality.** Verify a fresh event-identity ledger, explicit time cutoff, compatible labels and vocabulary, and fit/selection exclusions. The chronology discrepancy rules out a strict prospective claim on the current KuaiRand checkpoint.
- **Storage and operational generalization.** Measure cold cache, physical I/O and controlled dedicated client/server hosts. Vary concurrency or host resources only to answer an observed bottleneck. Public-cloud measurements require a separate experiment.
- **Adaptive serving detail.** Retain M4 compression resource traces for cohort-level mechanics. Pilot matched contextual RPC only with verified policy equivalence, retrieval counters and compact summary behavior. The native contextual frontier and current Global RPC frontier have distinct conditions.
