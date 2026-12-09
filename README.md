# 🧠 Unsupervised Learning Projects

A collection of hands-on **unsupervised machine learning** projects demonstrating how association rule mining and hierarchical clustering uncover hidden relationships, frequent patterns, and natural groupings in unlabeled data.

---

## 🌱 Project 1: Dry Bean Association Rule Mining (Apriori Algorithm)
Discovering frequent feature combinations and hidden associations across **13,611 dry bean samples** using the **Apriori algorithm**.

* **Objective:** Identify strong co-occurring morphological patterns and feature rules across dry bean attributes (such as area, perimeter, aspect ratio, compactness, and shape factors) without relying on predefined target labels.
* **Methodology & Workflow:**
  * **Data Discretization / Binning:** Converting continuous geometric measurements into categorical bins (e.g., *Low, Medium, High*) and one-hot encoded transactional formats suitable for market-basket-style rule mining.
  * **Frequent Itemset Generation:** Applying the **Apriori algorithm** with tuned `min_support` thresholds to extract common morphological trait combinations.
  * **Association Rule Extraction:** Generating `If -> Then` rules evaluated using **Support**, **Confidence**, and **Lift** to pinpoint statistically meaningful relationships between bean dimensions and shape characteristics.
* **Dataset:** [UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) (13,611 instances, 16 features)

---

## 🎬 Project 2: Movie Clustering (Agglomerative Hierarchical Clustering)
Grouping movies into nested, hierarchical clusters using **Agglomerative Clustering** based on shared genres, metadata, and content attributes.

* **Objective:** Build a bottom-up hierarchy of movie clusters to uncover natural sub-genres, thematic groupings, and content similarities without predefined labels.
* **Methodology & Workflow:**
  * **Feature Engineering & Preprocessing:** Encoding movie genres/metadata, scaling numerical attributes (ratings, popularity, runtime), and vectorizing text features (such as plot keywords or tags).
  * **Dendrogram Analysis:** Plotting hierarchical **dendrograms** using linkage methods (*Ward, Complete, Average*) to visualize how individual movies merge into broader thematic clusters and determine the optimal number of clusters.
  * **Agglomerative Clustering:** Fitting bottom-up hierarchical clusters and evaluating cluster cohesion using **Silhouette Score** and **Cophenetic Correlation Coefficient**.
  * **Cluster Profiling:** Inspecting dominant genres, average ratings, and key attributes within each discovered movie branch.
* **Dataset:** Movie metadata & ratings dataset (e.g., MovieLens / IMDb / TMDB)

---

## 🚀 Getting Started
```bash
# Clone the repository
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook
