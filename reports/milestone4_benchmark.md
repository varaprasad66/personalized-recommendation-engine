# Milestone 4 Benchmark Report: Two-Stage LightGBM LambdaRank & MMR

- **Evaluation Split**: `val` (strictly before `test`)
- **Ranker Training Split**: `ranker_train` (features strictly from `model_train`)
- **MLflow Enabled**: `True`
- **Elapsed Time**: `13.235s`
- **Peak Memory**: `286.82 MB`

## 1. Overall Validation Metrics (K=10)
| Model | Hit Rate@10 | Recall@10 | NDCG@10 | Coverage@10 | Diversity (ILD) | Gini Bias | Train (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_non_decayed` | 0.5016 | 0.3414 | 0.2762 | 0.0286 | 0.9556 | 0.9714 | 0.0319 |
| `popularity_exponential_hl14d` | 0.5016 | 0.3456 | 0.2780 | 0.0286 | 0.9778 | 0.9714 | 0.0305 |
| `als_f64_a40` | 0.2019 | 0.0952 | 0.0802 | 0.8257 | 0.8218 | 0.6030 | 0.1101 |
| `content_tfidf_svd64` | 0.1861 | 0.0687 | 0.0711 | 0.9029 | 0.2531 | 0.6204 | 0.1064 |
| `hybrid_als0.50_cnt0.30_pop0.20` | 0.3344 | 0.1870 | 0.1655 | 0.9429 | 0.6899 | 0.6681 | 0.0000 |
| `lgbm_lambdarank_n120` | 0.4669 | 0.3123 | 0.2562 | 0.2143 | 0.9673 | 0.9505 | 0.6099 |
| `lgbm_lambdarank_n120_mmr0.70` | 0.4511 | 0.2910 | 0.2452 | 0.2114 | 1.0000 | 0.9478 | 0.0000 |

## 2. User-Tier Breakdown (K=10)
| Model | Tier | Users | Hit Rate@10 | Recall@10 | NDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `popularity_non_decayed` | `warm` | 153 | 0.5686 | 0.2738 | 0.2644 |
| `popularity_non_decayed` | `light` | 114 | 0.4386 | 0.3946 | 0.2764 |
| `popularity_non_decayed` | `cold` | 50 | 0.4400 | 0.4267 | 0.3120 |
| `popularity_exponential_hl14d` | `warm` | 153 | 0.5686 | 0.2826 | 0.2680 |
| `popularity_exponential_hl14d` | `light` | 114 | 0.4386 | 0.3946 | 0.2763 |
| `popularity_exponential_hl14d` | `cold` | 50 | 0.4400 | 0.4267 | 0.3126 |
| `als_f64_a40` | `warm` | 153 | 0.3137 | 0.1161 | 0.0981 |
| `als_f64_a40` | `light` | 114 | 0.1404 | 0.1089 | 0.0914 |
| `als_f64_a40` | `cold` | 50 | 0.0000 | 0.0000 | 0.0000 |
| `content_tfidf_svd64` | `warm` | 153 | 0.3007 | 0.0732 | 0.0887 |
| `content_tfidf_svd64` | `light` | 114 | 0.1140 | 0.0928 | 0.0786 |
| `content_tfidf_svd64` | `cold` | 50 | 0.0000 | 0.0000 | 0.0000 |
| `hybrid_als0.50_cnt0.30_pop0.20` | `warm` | 153 | 0.4248 | 0.1495 | 0.1670 |
| `hybrid_als0.50_cnt0.30_pop0.20` | `light` | 114 | 0.1667 | 0.1323 | 0.0991 |
| `hybrid_als0.50_cnt0.30_pop0.20` | `cold` | 50 | 0.4400 | 0.4267 | 0.3126 |
| `lgbm_lambdarank_n120` | `warm` | 153 | 0.5294 | 0.2464 | 0.2457 |
| `lgbm_lambdarank_n120` | `light` | 114 | 0.3947 | 0.3507 | 0.2456 |
| `lgbm_lambdarank_n120` | `cold` | 50 | 0.4400 | 0.4267 | 0.3126 |
| `lgbm_lambdarank_n120_mmr0.70` | `warm` | 153 | 0.5033 | 0.2152 | 0.2292 |
| `lgbm_lambdarank_n120_mmr0.70` | `light` | 114 | 0.3947 | 0.3507 | 0.2428 |
| `lgbm_lambdarank_n120_mmr0.70` | `cold` | 50 | 0.4200 | 0.3867 | 0.3000 |
