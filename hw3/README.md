# Calibrated caption gates

Run from the repository root with Python 3.10. Follow the original README for dependencies, audio acquisition and feature generation. After scripts/prepare_features.py produces outputs/source/features, run

    python hw3/run.py

For an existing regenerated feature directory, set HW3_FEATURES to its absolute path. Only holders of the private original feature cache can use HW3_FEATURES=original. The public route regenerates features. Never use -O. Keep the working directory writable. If you use a separate evaluation environment install requirements-eval.txt there.

The runner validates the historical protocol and scientific inputs, then executes and checks A (calibration), B (stress rates), C (positions and aggregation) in order. A historical manuscript digest in protocol_record.json is provenance only. The portable runner does not require that draft. Generated files go under hw3/outputs. This directory contains dense features and must remain private. The listening rubric, final human records under pseudonym P01, and decisions are under listening_audit. The original monitoring status in analysis_protocol.md describes the time of the protocol freeze.

## Reading the checks

hw3/outputs/check.json reports exact when stored rank, gate, donor and resampling array digests match and the joint interval agrees within 1e-12. The original First and Mean12 thresholds remain fixed even when the regenerated estimates vary by up to 1e-5. The three new procedures use development scores only. The original two rates require exact rank and gate matches. Each verifier recomputes the reported statistics from the supplied scores.

On Windows, a new Python 3.10.22 evaluation environment reproduced all original-cache ranks. With separately regenerated CPU features from the previous source run, 44,158 of 44,160 B ranks matched. The runner explicitly distinguishes that observed array digest as documented_cpu_two_rank_differences. This second check was added after observing the discrepancy. It does not count as an exact match. Other rank digests fail review. CPU changes were 93 to 94 for the matched Mean12 random gate (50%, seed 11, source 1009672) and 196 to 195 for Mean12 (75%, seed 16, source 1009673). The original competing score gaps were below 0.000001. The maximum absolute MRR change was 8.30e-8 or less. No gate changed. The original two-rate ranks and all 13,800 C ranks matched. These checks reused existing features and do not constitute another download or hosted run.

The reference directory contains original numerical results. The cutoff plot can be regenerated separately with reportlab 4.4.9 via python hw3/figure.py. The CSV contains the original 17 disagreements. The pilot token counts document the separate 12-track LARP feasibility exercise and are excluded from estimation.

The listening judgments come from one author. No reasons were supplied. For S04 the middle excerpt ran about 9.72 seconds. The interface hid individual results, but the author knew aggregate findings and one track appeared in an earlier rank table. Do not infer independent listener agreement or caption accuracy.
