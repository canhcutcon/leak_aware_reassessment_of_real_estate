# Rental Price Prediction — Code Availability Repository

Code companion for the paper on machine-learning rental price prediction
(Singapore private/HDB residential rental transactions; Random Forest,
XGBoost, LightGBM, CatBoost). This repository contains **code only** — no
raw data is redistributed here. See [Data availability](#data-availability)
below for why, and how to reconstruct the inputs.

## Repository structure

```
.
├── src/                          # data collection & merging pipeline
│   ├── main.py                   # merges per-agency transaction exports into
│   │                              #   property_transactions.csv (+ dated snapshot)
│   ├── fetch_data_proguru.py     # scrapes PropertyGuru listings by project name
│   ├── map-data-onemap.py        # enriches postal codes with project name via OneMap API
│   ├── match_data.py             # matches transactions to nearest listing (bedrooms,
│   │                              #   floorArea, psf, district, ...) -> rent_transactions_enriched.csv
│   ├── distinguin_rent_sale.py   # splits merged records into rent vs sale subsets
│   ├── data_processor/           # DataMerger / DataValidator / PropertyDataProcessor classes
│   └── utils/logger.py
│
└── (repo root)                   # analysis pipeline, reads rent_transactions_enriched.csv
    ├── sncs_pipeline.py          # THE pipeline. One script, one environment, one
    │                              #   number per quantity. Produces every table in the
    │                              #   paper and writes results/manifest.json
    ├── make_tables.py            # formats manifest.json -> results/tables.md and
    │                              #   results/diff_vs_manuscript.md (no models re-run)
    ├── tiebreak_sensitivity.py   # quantifies how much each reported quantity moves
    │                              #   under different orderings of same-day records
    ├── render_figure8.py         # regenerates the price-vs-area scatter figure
    └── _superseded/              # scripts behind earlier drafts, retained for
                                   #   provenance only — see _superseded/README.md
```

### Why there is only one analysis script

Earlier drafts drew their tables from six separate scripts running on three
different analysis populations with six different LightGBM configurations, in
two different Python/scikit-learn environments; some tables combined rows from
different runs. Those scripts are in `_superseded/`. Everything is now produced
by a single execution of `sncs_pipeline.py`, and every table in
`results/tables.md` carries a provenance line recording

```
population × prediction-time information × split × model × library versions
```

## Environment

The numbers reported in the paper were produced with:

- **Python 3.10.x**
- **scikit-learn == 1.7.2** (pinned in `requirements.txt`)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` version matters: `LinearRegression`/OLS baseline numbers
drift noticeably across sklearn 1.7 → 1.9 (observed ≈0.10 R² shift on this
dataset), while the tree ensembles (RandomForest/XGBoost/LightGBM/CatBoost)
are stable across versions. Reproduce with the pinned version if you need
to match the paper's linear-regression baseline exactly.

`map-data-onemap.py` reads its OneMap API bearer token from the
`ONEMAP_ACCESS_TOKEN` environment variable — request your own token at
https://www.onemap.gov.sg/apidocs/ (do not hardcode tokens in source).

## Data availability

**No CSV/XLSX data files are included in this repository.** The modelling
dataset (`rent_transactions_enriched.csv`) is built from residential rental
transaction records that real-estate salespersons are required to lodge
with Singapore's **Council for Estate Agencies (CEA)** under the Estate
Agents Act — the raw per-transaction records used here were obtained
through agency-side transaction-management exports, not a redistributable
public bulk download, so we cannot republish them. The listing-enrichment
data (`rent_df.csv`, `sale_df.csv`, `castle_green_listings*.csv`) was
collected by scraping PropertyGuru, whose Terms of Use prohibit
redistributing scraped listing data.

To reproduce the pipeline end-to-end you will need to supply your own copy
of these files with the schemas below (all scripts read them from the
repository root / `src/storage/...` — adjust paths as needed):

**`rent_transactions_enriched.csv`** (required by every top-level script)

| Column                                                                                    | Notes                                                        |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `Transaction No`, `Registration Number`                                                   | CEA lodgment identifiers                                     |
| `Block`, `Floor`, `Unit Number`, `Postal Code`, `Project Name`                            | property identifiers                                         |
| `Property Type`                                                                           | Condominium / HDB / Landed / ...                             |
| `Transaction Date`, `Submission Date`, `Resubmission Date`                                | ISO `YYYY-MM-DD`                                             |
| `Sale/Rental Type`, `Status`                                                              | e.g. `Whole Rental`, `Outstanding`/`Finalized`               |
| `Transaction Price`                                                                       | monthly rent, SGD                                            |
| `bedrooms`, `bathrooms`, `floorArea`, `psf`, `district`, `region`, `intentType`, `tenure` | added by `match_data.py` from the PropertyGuru listing match |

**`src/storage/data/rent_df.csv`** — PropertyGuru rental listings, output of
`fetch_property_data_for_rent()` in `fetch_data_proguru.py` (columns:
`projectName, title, price, bedrooms, bathrooms, floorArea, psf, district,
districtCode, region, tenure, propertyType, ...`).

**`src/storage/predict/transactions_rent_df.csv`** — the rent-only subset
of the merged transactions, output of `distinguin_rent_sale.py`.

If you have legitimate access to CEA/agency transaction exports and
PropertyGuru listing data, `src/main.py` → `src/map-data-onemap.py` →
`src/fetch_data_proguru.py` → `src/match_data.py` → `src/distinguin_rent_sale.py`
reproduces the full collection/merge pipeline in that order.

## Reproducing the paper's tables

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # bổ sung nếu thiếu: pandas scikit-learn lightgbm xgboost catboost matplotlib

python reproduce_results.py --data rent_transactions_enriched.csv --out results_recomputed
python revision_pipeline.py
python results_section_recompute.py stage0
python results_section_recompute.py stage1 <model_name>   # per model
python results_section_recompute.py stage2
python enrichment_recompute.py
python verify_table1.py
python verify_cluster_chars.py
```

Each script is self-contained and writes a `*.md`/`*.json` results file
next to itself; see the module docstring at the top of each script for the
exact paper table/claim it reproduces.
