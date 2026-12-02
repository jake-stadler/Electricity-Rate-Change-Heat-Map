# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A US county-level heat map of residential electricity rate changes, both absolute ($/kWh) and percent, with **2020 as the baseline**. It will be published with a blog post. No existing public dataset provides population-weighted residential rates below the state level. That is the gap this project fills. Accuracy and stated margins of error are central, so validate every step.

## Environment

- Conda env `data-center-project` (Python 3.15) is the PyCharm project interpreter. Conda is not on PATH in Git Bash, so call `~/miniconda3/Scripts/conda.exe` or `~/miniconda3/envs/data-center-project/python` directly.
- Installed from conda-forge: pandas, geopandas, pyogrio, openpyxl, matplotlib, jupyterlab, ipykernel. Running python without activating the env prints a harmless `GDAL_DATA` warning.
- All code is Python/pandas. Work happens in **numbered Jupyter notebooks** (`01_...ipynb`, `02_...ipynb`) run from PyCharm, with one validation step per notebook so results can be checked stepwise. Put the validation output, such as tables and diffs against published totals, in the notebook itself.
- The Census API requires a key. Read it from the `CENSUS_API_KEY` environment variable. Never hardcode it or ask for it in chat.
- Prefer APIs, or documented download URLs fetched in code, so the pipeline is reproducible. When neither exists, the user adds source files to `Data/` by hand as needed. Cache raw inputs in `Data/`.

## Method

- **Data sources (use existing open data, don't rebuild it):**
  - EIA-861 annual (`Sales_Ult_Cust_YYYY.xlsx`: utility × state residential revenue, MWh, customers; `Service_Territory_YYYY.xlsx`: utility → county list)
  - Census 2020 Decennial DHC (households = occupied housing units, table H3, `H3_002N`)
  - HIFLD/ArcGIS utility service territory polygons
- **Output is annual**, not monthly. EIA-861M covers only a sample of utilities.
- **Use IPF, not a simple weighted average.** The rows are counties, with margins set to household counts. The columns are utilities, with margins set to EIA-861 residential customers per utility-state. The seed matrix is the territory overlap. The user chose IPF deliberately to handle counties split between providers, so don't propose replacing it. The seed matrix sets which county–utility pairs can be non-zero, so validate the territory overlap carefully, cross-checking with EIA `Service_Territory` and the OpenEI zip→utility lookup.
- **Base for customer counts = Census housing units (occupied + vacant), not households** (the user's decision). Second and seasonal homes have their own meters but aren't households.
- **Housing units vs customers (`01_census_ingest.ipynb`):** customers per housing unit across states has median 0.990, coefficient of variation 5.8%, and IQR 0.050, against 0.097 per household. Its correlation with vacancy is about 0. It still runs low in apartment-heavy places (HI 0.76, DC, NY).
- **County customer factors (`02_county_customer_factors.ipynb`):** customers per housing unit = b0 + Σ b·(county shares: 5+ unit buildings from ACS B25032, rural from DHC H2, seasonal from DHC H5_006N). This is fit across 46 states. County estimates are then rescaled to EIA state totals. The output, `Data/02_county_customer_factors_2020.csv`, is a **candidate** IPF row margin: the specification isn't settled yet.
- **Validation by closed utility–county groups:** connect the utility ↔ county links in EIA `Service_Territory`, take the connected groups that are smaller than a whole state, and compare each group's estimated customers with its utilities' actual customers. About 30 plausible groups. In 2020, switching the base from households to housing units was the biggest gain (log-ratio RMSE 0.195 → 0.131). County factors added a little more. Apartment share alone had the lowest customer-weighted error.
- **EIA "Adjustment YYYY" rows** (Utility Number 99999, imputed, per state × balancing authority) are two different things:
  - **Positive rows (3.44M residential, 2020)** are the short-form (EIA-861S) utilities' residential customers. Those ~1,730 utilities appear in `Service_Territory` and `Short_Form_YYYY.xlsx` (total customers only), not in `Sales_Ult_Cust`. They're allocated as total × state residential share, which sums back to the adjustment exactly.
  - **Negative rows (−0.61M, 2020; CA −357K, AZ −79K)** belong to no utility. They're in state totals but in no utility column, so the IPF must reconcile the two margins explicitly.
- `helpers.py` holds the shared state lookups and the EIA-to-Census county-name matching, including pre-2020 AK/SD/VA names.
- **EIA customer counting** follows EIA's own rule, from the footnote in `Sales_Ult_Cust`. Customers and sales = Parts A + B + D. Revenue = Parts A + B + C + D. Exclude `Behind the Meter` ownership rows from customer counts. Part B (Energy-only) and Part C (Delivery) count the same retail-choice customers, so add one of them, never both. For rates, combine delivery and energy revenue. This matters in CA (CCAs), NY, MA, NJ, CT, NH, ME, RI, DC and DE as well as the deferred states.
- **Validation target for EIA aggregates:** EIA's state-level file `https://www.eia.gov/electricity/data/state/sales_annual_a.xlsx` (sheet "Total Electric Industry"). Despite the footnote, its published customer counts *include* Behind-the-Meter customers. Our sums (which exclude them) differ from it by exactly the BTM count in each state, and that is the check notebook 01 asserts.
- **Deferred states:** TX, PA, OH, IL and MD are excluded from the rate analysis until the other states are mapped and validated. They stay in the household-vs-customer comparison, but flagged. Split delivery/energy states (CA, NY, MA, ...) are included.
- **Rates are nominal.** A CPI-adjusted layer may be added later.
- **Pending decision:** pick one stable county geometry and crosswalk later vintages to it (CT switched to planning regions in 2022, and some AK boundaries changed).

## Reference material

- `Writing sources/`: papers for the blog post (Fed and MIT CEEPR working papers on data centers and electricity prices).
- `Sources tracker.xlsx`: the user's source log.
- `Data/Data_Centers_Database - FracTracker Data Centers.csv`: data center locations.
- OpenEI "Utility Companies and Rates by Zipcode" (2011–2024, data.openei.org) is utility-level EIA rates repeated across zips, not a population-weighted zip average. Use it only as a territory cross-check.
- Charts in notebooks use matplotlib. Categorical colors: `#257de0` (blue), `#f47230` (orange), then gray `#9c9c9c` for de-emphasized or excluded groups. Pair color with a second encoding (marker shape or label) and a legend.
