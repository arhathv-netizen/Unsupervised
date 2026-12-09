# 1. Movie Clustering Analysis (Hierarchical vs. K-Means)

An unsupervised machine learning notebook that performs hierarchical agglomerative clustering and K-Means clustering on a movie dataset using `Rating` and `Popularity_Score`.

## Overview

The workflow loads a 200-movie dataset, inspects data types and missing values, standardizes two numerical features (`Rating` and `Popularity_Score`), visualizes hierarchical merge distances via a dendrogram, fits 3-cluster models using Ward linkage and K-Means, compares cluster assignments with silhouette scores and a cross-tabulation matrix, and renders side-by-side scatterplots.

## Dataset

The notebook reads `movie_clustering_dataset.csv` from Google Drive at `/content/drive/MyDrive/ML/Unsupervised learning/Aglomerative clustering/movie_clustering_dataset.csv`.

| Column | Type | Non-Null Count | Description / Range |
| :--- | :--- | :---: | :--- |
| `Movie_ID` | `int64` | 200 | Unique movie identifier (1 to 200) |
| `Movie_Title` | `object` | 200 | Movie title (200 unique values) |
| `Genre` | `object` | 200 | Movie genre (10 unique categories) |
| `Release_Year` | `int64` | 200 | Release year (2000 to 2026) |
| `Rating` | `float64` | 200 | Movie rating (4.8 to 8.6) |
| `Runtime_Minutes` | `int64` | 200 | Runtime in minutes (70 to 170) |
| `Popularity_Score` | `int64` | 200 | Popularity score (17 to 100) |

## Dependencies

* `numpy`
* `pandas`
* `matplotlib`
* `seaborn`
* `scipy` (`linkage`, `dendrogram`, `fcluster`)
* `scikit-learn` (`AgglomerativeClustering`, `KMeans`, `StandardScaler`, `silhouette_score`)

## Notebook Workflow

1. **Setup & Imports:** Imports core data, visualization, SciPy hierarchy, and scikit-learn clustering/preprocessing/metric modules, suppresses warnings, applies the `whitegrid` Seaborn theme, and sets the NumPy random seed to `42`.
2. **Data Loading & Inspection:** Loads the CSV into `data` and calls `data.info()` to verify 200 entries and zero null values.
3. **Feature Scaling & Dendrogram:** Extracts `Rating` and `Popularity_Score`, standardizes them with `StandardScaler`, and plots a Ward linkage dendrogram (`color_threshold=6`) with a dashed red reference line at `y=10`.
4. **Clustering & Evaluation:** Fits `AgglomerativeClustering(n_clusters=3, linkage="ward")` (`HC_Cluster`) and `KMeans(n_clusters=3, n_init=10, random_state=42)` (`KM_Cluster`), plots side-by-side scatterplots annotated with `silhouette_score`, and generates `pd.crosstab(data["HC_Cluster"], data["KM_Cluster"])`.

## Setup & Usage Notes

* **Google Colab & Drive Path:** Update the `pd.read_csv(...)` path if running locally or if your Drive directory uses the standard spelling `Agglomerative clustering`.
* **Randomness & Reproducibility:** `np.random.seed(42)` and `KMeans(..., random_state=42, n_init=10)` are configured for reproducible K-Means initialization.
----
----
----
----

# 2. Dry Bean Association Rule Mining (Apriori)

A Python notebook that applies association rule mining using the Apriori algorithm (`apyori`) to the Dry Bean dataset (`13,611` records and `17` columns) after discretizing selected numerical attributes into quantile bins.

## Overview

The notebook installs and imports `apyori` alongside `pandas`, loads `Dry_Bean.csv`, bins `Area`, `Perimeter`, and `Compactness` into three quantile categories (`Low`, `Medium`, `High`), formats each row as a list of string items, mines length-2 association rules (`min_support=0.02`, `min_confidence=0.3`, `min_lift=1.2`), parses rule metrics into a DataFrame, and ranks the discovered rules by support.

## Dataset

The notebook reads `Dry_Bean.csv` from Google Drive at `/content/drive/MyDrive/ML/Unsupervised learning/NEW PROJECT/Dry_Bean.csv`. It contains `13,611` rows and `17` columns (`Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`, and `Class` across 7 bean categories including `SEKER`, `BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, and `SIRA`).

| Discretized / Key Column | Role in Notebook | Binning / Details |
| :--- | :--- | :--- |
| `Area` | Binned into transaction items | 3 quantiles (`Low`, `Medium`, `High`) |
| `Perimeter` | Binned into transaction items | 3 quantiles (`Low`, `Medium`, `High`) |
| `Compactness` | Binned into transaction items | 3 quantiles (`Low`, `Medium`, `High`) |
| `Class` | Bean variety label (`7` unique classes) | Retained as string item in transactions |
| Remaining 13 columns | Retained as string items in transactions | Unbinned numerical measurements (`MajorAxisLength` through `ShapeFactor4`)

## Dependencies

* `pandas`
* `apyori` (`apriori`)

## Notebook Workflow

1. **Install & Import:** Runs `!pip install apyori` and imports `pandas` as `pd` and `apriori` from `apyori`.
2. **Data Loading & Inspection:** Loads `Dry_Bean.csv` into `df` and inspects `df.shape` (`(13611, 17)`) and `df.columns`.
3. **Quantile Binning & Transaction Formatting:** Uses `pd.qcut(..., q=3, labels=['Low', 'Medium', 'High'])` on `Area`, `Perimeter`, and `Compactness`, joins non-null values per row into a comma-separated `Items` string, splits into lists in `df_new['Items']`, and converts to `transactions`.
4. **Rule Mining & Ranking:** Runs `apriori(transactions=transactions, min_support=0.02, min_confidence=0.3, min_lift=1.2, min_length=2, max_length=2)`, extracts 8 rules via a custom `inspect()` helper into `result` (`Item1`, `Item2`, `support`, `confidence`, `lift`), and sorts top rules with `result.nlargest(n=10, columns="support")`.

## Setup & Usage Notes

* **Google Colab & Drive Path:** Update the `pd.read_csv(...)` path if running outside Google Colab or if your Google Drive directory differs.
* **Transaction Granularity:** Because all columns (including unbinned continuous floats and quantile labels) are converted to strings and split on `,`, `Item1` and `Item2` in the resulting pairs represent matched item tokens from the transaction lists (`8` rules returned for the configured thresholds).
