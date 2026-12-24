# Round 3 analysis

Code and summary results for *AI Governance in Credit Decisions: Why Accurate
Risk Scores May Not Improve Peer-to-Peer Lending*.

## Data
Download version 3 of the dataset (https://doi.org/10.17632/wb3ndt69gf.3) and place
`P2P_Macro_Data.dta` beside the scripts. Expected SHA-256:
`6f86ec38f392ec08e1cc8438348cb8a7983057de7a58005deb4e71d5ee79bd99`

## Run
Install the packages in `r3_outputs/requirements_lock.txt`, then run in this order:

1. `python r3_01_build_cohort.py P2P_Macro_Data.dta`
2. `python r3_02_develop_models.py`
3. `python r3_02b_refit_mlp.py`
4. `python r3_03_calibrate_threshold.py`
5. `python r3_04_final_test.py`
6. `python r3_05_additional_analyses.py P2P_Macro_Data.dta`
7. `python r3_07_unemployment_redesign.py P2P_Macro_Data.dta`
8. `python r3_08_representativeness.py P2P_Macro_Data.dta`

Python 3.14.7, scikit-learn 1.9.0. Each script starts with a description of its
rules. Step 04 opens the test period and refuses to run twice in the same folder.
Steps 05, 07 and 08 hold analyses added after the test period was opened. Step 07 needs an
internet connection: it downloads official state unemployment rates from the U.S. Bureau
of Labor Statistics. The rates used are saved in `07_state_unemployment.csv`; it reuses
that file if `07_source.json` is beside it. `r3_06_reproduce_and_package.py` repeats
scripts 01 to 05 and compares every result table.

## Results
`r3_outputs/` holds the summary tables behind the paper and `03_LOCKED_DESIGN.json`,
written before the test period was opened. Loan-level files are not included.
Running the scripts recreates them.

## Reproduction check
A complete rerun in an empty folder on 24 December 2026, on the same computer, reproduced all 26 result tables to within 0.000001.
Steps 07 and 08 were added afterwards and were not part of that rerun.
