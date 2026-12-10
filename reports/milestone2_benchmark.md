# Milestone 2 Benchmark Report: Popularity Baselines

- **Evaluation Split**: `val` (strictly before `test`)
- **Device**: `cpu`
- **Exclude Seen Items**: `False`
- **Exclude Unavailable (`available=false` only)**: `True`
- **Elapsed Time**: `0.223s`
- **Peak Memory**: `69.54 MB`

## 1. Overall Validation Metrics
| Model | K | Hit Rate@K | Recall@K | NDCG@K | Coverage@K | Diversity (ILD) | Gini Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_non_decayed` | 5 | 0.4385 | 0.2766 | 0.2646 | 0.0143 | 0.9000 | 0.9857 |
| `popularity_non_decayed` | 10 | 0.5016 | 0.3414 | 0.2762 | 0.0286 | 0.9556 | 0.9714 |
| `popularity_non_decayed` | 20 | 0.5678 | 0.4106 | 0.2938 | 0.0571 | 0.9842 | 0.9429 |
| `popularity_exponential_hl14d` | 5 | 0.4385 | 0.2766 | 0.2646 | 0.0143 | 0.9000 | 0.9857 |
| `popularity_exponential_hl14d` | 10 | 0.5016 | 0.3456 | 0.2780 | 0.0286 | 0.9778 | 0.9714 |
| `popularity_exponential_hl14d` | 20 | 0.5710 | 0.4122 | 0.2940 | 0.0571 | 0.9842 | 0.9429 |

## 2. User-Tier Breakdown (K=10)
| Model | Tier | Users | Hit Rate@10 | Recall@10 | NDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `popularity_non_decayed` | `warm` | 153 | 0.5686 | 0.2738 | 0.2644 |
| `popularity_non_decayed` | `light` | 114 | 0.4386 | 0.3946 | 0.2764 |
| `popularity_non_decayed` | `cold` | 50 | 0.4400 | 0.4267 | 0.3120 |
| `popularity_exponential_hl14d` | `warm` | 153 | 0.5686 | 0.2826 | 0.2680 |
| `popularity_exponential_hl14d` | `light` | 114 | 0.4386 | 0.3946 | 0.2763 |
| `popularity_exponential_hl14d` | `cold` | 50 | 0.4400 | 0.4267 | 0.3126 |

## 3. Tier Recommendation Overlap (Jaccard @ K=10)
- `popularity_non_decayed`: {'cold_vs_light': 1.0, 'cold_vs_warm': 1.0, 'light_vs_warm': 1.0}
- `popularity_exponential_hl14d`: {'cold_vs_light': 1.0, 'cold_vs_warm': 1.0, 'light_vs_warm': 1.0}
