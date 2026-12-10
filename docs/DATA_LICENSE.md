# Dataset Licensing & Redistribution Policy

## Retailrocket Recommender System Dataset

- **Source**: Publicly published by Retailrocket on Kaggle (`retailrocket/ecommerce-dataset`).
- **Scope**: ~4.5 months of anonymized e-commerce clickstream events (`events.csv`), weekly item property snapshots (`item_properties_part1.csv`, `item_properties_part2.csv`), and category taxonomy (`category_tree.csv`).
- **Privacy & Anonymization**: All visitor IDs, item IDs, and most property keys/values are hashed/anonymized. Numeric values are encoded with an `n` prefix (e.g., `n5.000`). Only structural keys `categoryid` and `available` are unhashed.

## Redistribution & Repository Policy

1. **No Redistribution**: Raw Retailrocket CSV files and derived Parquet datasets **must not** be committed to Git or redistributed with this repository.
2. **Git Enforcement**: `.gitignore` excludes `data/`, `*.csv`, `*.parquet`, `*.duckdb`, `models/`, `mlruns/`, and `artifacts/`.
3. **Manual User Acquisition**: Users must obtain the dataset directly from Kaggle under its applicable terms of use and place the CSV files in `data/raw/`:
   - `data/raw/events.csv`
   - `data/raw/item_properties_part1.csv`
   - `data/raw/item_properties_part2.csv`
   - `data/raw/category_tree.csv`
4. **Offline Synthetic Testing**: All automated tests and CI checks use deterministically generated synthetic Retailrocket-schema fixtures (`--synthetic`), ensuring zero dependency on external downloads or redistributed data.
