# Milestone 3 Benchmark Report: Popularity vs ALS vs Content vs Weighted Hybrid

- **Evaluation Split**: `val` (strictly before `test`)
- **ALS Active Device**: `cpu`
- **Exclude Seen Items**: `False`
- **Elapsed Time**: `0.853s`
- **Peak Memory**: `172.52 MB`

## 1. Overall Validation Metrics
| Model | K | Hit Rate@K | Recall@K | NDCG@K | Coverage@K | Diversity (ILD) | Gini Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_non_decayed` | 5 | 0.4385 | 0.2766 | 0.2646 | 0.0143 | 0.9000 | 0.9857 |
| `popularity_non_decayed` | 10 | 0.5016 | 0.3414 | 0.2762 | 0.0286 | 0.9556 | 0.9714 |
| `popularity_non_decayed` | 20 | 0.5678 | 0.4106 | 0.2938 | 0.0571 | 0.9842 | 0.9429 |
| `popularity_exponential_hl14d` | 5 | 0.4385 | 0.2766 | 0.2646 | 0.0143 | 0.9000 | 0.9857 |
| `popularity_exponential_hl14d` | 10 | 0.5016 | 0.3456 | 0.2780 | 0.0286 | 0.9778 | 0.9714 |
| `popularity_exponential_hl14d` | 20 | 0.5710 | 0.4122 | 0.2940 | 0.0571 | 0.9842 | 0.9429 |
| `als_f64_a40` | 5 | 0.1514 | 0.0731 | 0.0736 | 0.6657 | 0.8186 | 0.7225 |
| `als_f64_a40` | 10 | 0.2019 | 0.0952 | 0.0802 | 0.8257 | 0.8218 | 0.6030 |
| `als_f64_a40` | 20 | 0.2461 | 0.1189 | 0.0882 | 0.8943 | 0.8238 | 0.4911 |
| `content_tfidf_svd64` | 5 | 0.1451 | 0.0446 | 0.0708 | 0.5657 | 0.0297 | 0.7645 |
| `content_tfidf_svd64` | 10 | 0.1861 | 0.0687 | 0.0711 | 0.9029 | 0.2531 | 0.6204 |
| `content_tfidf_svd64` | 20 | 0.2429 | 0.1128 | 0.0796 | 0.9829 | 0.5095 | 0.5438 |
| `hybrid_als0.50_cnt0.30_pop0.20` | 5 | 0.2681 | 0.1379 | 0.1565 | 0.7571 | 0.6839 | 0.7649 |
| `hybrid_als0.50_cnt0.30_pop0.20` | 10 | 0.3344 | 0.1870 | 0.1655 | 0.9429 | 0.6899 | 0.6681 |
| `hybrid_als0.50_cnt0.30_pop0.20` | 20 | 0.3849 | 0.2418 | 0.1768 | 0.9914 | 0.8195 | 0.5834 |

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

## 3. Tier Recommendation Overlap (Jaccard @ K=10)
- `popularity_non_decayed`: {'cold_vs_light': 1.0, 'cold_vs_warm': 1.0, 'light_vs_warm': 1.0}
- `popularity_exponential_hl14d`: {'cold_vs_light': 1.0, 'cold_vs_warm': 1.0, 'light_vs_warm': 1.0}
- `als_f64_a40`: {'cold_vs_light': 0.0, 'cold_vs_warm': 0.0, 'light_vs_warm': 0.83045}
- `content_tfidf_svd64`: {'cold_vs_light': 0.0, 'cold_vs_warm': 0.0, 'light_vs_warm': 0.753165}
- `hybrid_als0.50_cnt0.30_pop0.20`: {'cold_vs_light': 0.032154, 'cold_vs_warm': 0.038023, 'light_vs_warm': 0.739394}
