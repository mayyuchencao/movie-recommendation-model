# movie-recommendation-model

Saima:

Used bpr.ipnyb to create 1Mbpr.ipynb to use the 1M dataset: https://www.kaggle.com/code/christine12/movielens-1m-dataset-python-pandas/input?select=movies.dat

The original files are movies.txt, ratings.txt, and users.txt; they are converted into 1M*.csv files.

Within the-movies-datset, the .npy files used by the code and the corresponding .csv files  can be found.
- 1Muser.npy only contains the first column of 1Muser.csv: the ID of the users, 1 , 2, ..., 6040
- 1Mrating.npy contains only the first three columns of 1Mrating.csv: userId (1 - 6040), movieId (1-3952, some value missing), rating (1-5, whole numbers only)
- 1Mmovie.npy only contains the first column of 1Mmovie.csv, the ID of the movies: 1, 2, ..., 3952
    - There are some missing movie IDs, so there's really 3883 movies.
    - After importing the 1Mmovie.npy file into an ndarray, I add an 0-index column to be able to properly identify the movies and run the prediction model

The small_*.csvs are the csv files of the original .npy files used by bpr.ipynb, we don't need them.

The output.csv is what the generated ds traning set looks like

