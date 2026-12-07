# movie-recommendation-model

Used 1M dataset: https://www.kaggle.com/code/christine12/movielens-1m-dataset-python-pandas/input?select=movies.dat

Modfied from: https://github.com/leafinity/gradient_dscent_svd/tree/master

The original files from the dataset are movies.txt, ratings.txt, and users.txt; they are converted into 1M*.csv files.

Within the-movies-datset, the .npy files used by the code and the corresponding .csv files  can be found.
- 1Muser.npy only contains the first column of 1Muser.csv: the ID of the users, 1 , 2, ..., 6040
- 1Mrating.npy contains only the first three columns of 1Mrating.csv: userId (1 - 6040), movieId (1-3952, some value missing), rating (1-5, whole numbers only)
- 1Mmovie.npy only contains the first column of 1Mmovie.csv, the ID of the movies: 1, 2, ..., 3952
    - There are some missing movie IDs, so there's really 3883 movies.
    - After importing the 1Mmovie.npy file into an ndarray, I added an 0-index column to be able to properly identify the movies and run the prediction model

The small_*.csvs are the csv files of the original .npy files used by bpr.ipynb, we don't need them.

The output.csv is what the generated ds traning set looks like

## Federated BPR experiment on MovieLens 1M

The [experiment notebook](gradient_dscent_svd/1Mbpr_DP_updated.ipynb) simulates 6,040 user clients. It treats ratings of 4 or 5 stars as positive feedback and randomly holds out about 20% of each eligible user's positives for testing. The saved run used 100 communication rounds, about 500 sampled clients per round, 5 local BPR steps per round, 32-dimensional embeddings, and a clipping threshold of `C = 1`. The five settings used the same client sampling schedule.

### Overall results

| Setting | Noise multiplier | Epsilon | Recall@10 | NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Popularity baseline | — | — | 0.15190 | 0.15540 |
| Non-private federated BPR | 0 | ∞ | 0.01122 | 0.01128 |
| Clipping only | 0 | ∞ | 0.01122 | 0.01128 |
| Clipping and Gaussian noise | 0.5 | 39.47 | 0.00473 | 0.00430 |
| Clipping and Gaussian noise | 1.0 | 5.95 | 0.00470 | 0.00425 |
| Clipping and Gaussian noise | 2.0 | 1.85 | 0.00495 | 0.00442 |

The notebook computes Recall@10 as the number of held-out positives in the top 10 divided by the smaller of 10 and the total number of held-out positives for that user. Epsilon is the accountant estimate for the noisy shared movie model after 100 rounds at delta = 6.93 × 10⁻⁵. Per-user embeddings, evaluation results, and raw training logs are outside the scope of those estimates.

The recorded rounds showed 0% of updates clipped, and the clipping-only and non-private metrics matched. All five federated settings scored below the popularity baseline. The noisy settings scored lower than the clipping-only control, with similar scores across the three noise levels.

### Results by user taste

Users were grouped by the average popularity of their training positives. Group 0 had the least popular tastes and group 3 had the most popular tastes. The percentages below are relative NDCG@10 decreases from each group's non-private result.

| Group | Mean training positives | Non-private NDCG@10 | Clipping only | Noise 0.5 | Noise 1.0 | Noise 2.0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (most niche) | 126 | 0.0137 | 0.0% | 44.3% | 48.0% | 48.1% |
| 1 | 89 | 0.0116 | 0.0% | 66.2% | 64.7% | 61.9% |
| 2 | 57 | 0.0113 | 0.0% | 64.8% | 66.3% | 65.0% |
| 3 (most mainstream) | 31 | 0.0086 | 0.0% | 80.2% | 76.8% | 73.8% |

The most mainstream group had a larger relative decrease than the most niche group at all three noise levels in this run. Training history length and baseline NDCG differed across groups. This single run leaves the effect of taste popularity unresolved.
