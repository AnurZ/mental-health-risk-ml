# Data

Nothing in this folder is committed to git.

- `raw/LLCP2025.XPT`: the CDC BRFSS 2025 survey file (SAS transport format, ~800 MB). Notebook `01_data_cleaning` downloads it automatically from
  https://www.cdc.gov/brfss/annual_data/2025/files/LLCP2025XPT.zip
- `processed/brfss2025_train.csv`, `processed/brfss2025_test.csv`: the cleaned 80/20 split written by notebook `01_data_cleaning`.

Codebook and documentation: https://www.cdc.gov/brfss/annual_data/annual_2025.html
