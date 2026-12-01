# Verification record — 2026-12-01

- Complete original v2.4 notebook: successful exit, 13 code cells and 3 figures.
- Python 3.13.5, Linux, with library versions recorded in `full_notebook_verification.json`. The original declared versions are preserved in `requirements-reference.txt` at the root.
- Maximum difference across 14,400 individual Gaussian losses: 7.993605777301127e-15. Timings are machine-dependent and are not compared.
- Historical CSVs, disk experiment and validation diagnostics passed their original numerical tolerances. Full comparisons are in `reproduction_comparison.json`.
- The original FR/EN comparison and a separate reference EN/HAL LaTeX comparison each found 48 identical labelled displays. Neither establishes equivalence of entire manuscripts or validity of proofs.
- Syntax of all 20 original Python scripts checked; the input notebook was valid and had no archived error outputs.
- In the code-only candidate, both manuscript source files are excluded. The modified last two notebook cells were executed separately with the actual rerun data and a new context; the report `code_only_final_cells.json` records that the source comparison was skipped. The earlier 11 code cells retain actual outputs from the successful original run. A complete new execution of the adapted notebook has not been performed.

The archived input tables and dataset bytes are retained. The numerical verification is not peer review. No repository has been created or published by this preparation.
