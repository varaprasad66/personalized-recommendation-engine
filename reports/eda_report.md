# Initial EDA Report (synthetic-retailrocket-schema)

## 1. Dataset Overview
- **Total Events**: 15,000
- **Unique Visitors**: 1,016
- **Unique Items**: 400
- **Unique Visitor-Item Pairs**: 7,559
- **Item Property Snapshots**: 25,000
- **Distinct Properties**: 7 (n-prefixed rows: 10,725, 42.90%)
- **Categories**: 45
- **Interaction Matrix Sparsity**: 0.981400
- **Time Range**: 2015-06-01 00:03:07 UTC -> 2015-09-28 23:58:54 UTC

## 2. Event Funnel & Skew
| Event | Count | Share |
| :--- | ---: | ---: |
| `view` | 14,076 | 93.84% |
| `addtocart` | 619 | 4.13% |
| `transaction` | 305 | 2.03% |

- `addtocart / view`: 0.0440
- `transaction / view`: 0.0217
- `transaction / addtocart`: 0.4927

## 3. Long-Tail User & Item Activity
- **Visitor Events**: mean=14.76, median=3.0, p90=16.0, max=3047, 1-event share=26.18%
- **Item Events**: mean=37.5, median=14.0, p90=57.1, max=2017

## 4. Leak-Free 4-Way Temporal Splits
| Split | Rows | Visitors | Items | Start (UTC) | End (UTC) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `model_train` | 9,000 | 857 | 400 | 2015-06-01 00:03:07 UTC | 2015-08-12 00:42:57 UTC |
| `ranker_train` | 2,250 | 446 | 340 | 2015-08-12 01:00:01 UTC | 2015-08-30 01:19:40 UTC |
| `val` | 1,500 | 317 | 299 | 2015-08-30 01:59:41 UTC | 2015-09-10 16:18:39 UTC |
| `test` | 2,250 | 430 | 340 | 2015-09-10 16:50:41 UTC | 2015-09-28 23:58:54 UTC |

## 5. Validation User Tiers (Strictly from `model_train` + `ranker_train` History)
- **Warm** (>=5 prior events): 171
- **Light** (1-4 prior events): 106
- **Cold** (0 prior events): 40

## 6. Point-in-Time Item Snapshot (As-Of `model_train_end`)
- **Cutoff**: 2015-08-12 00:49:46 UTC
- **Snapshot Items**: 400
- **Available (`true`)**: 350
- **Unavailable (`false`)**: 50
- **Missing Availability (`NULL`)**: 0
- **Items Without Properties**: 0
- **Max Category Depth**: 4
