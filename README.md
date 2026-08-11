# Customer Segmentation using K-Means & DBSCAN

An unsupervised machine learning project focused on customer segmentation using transactional retail data.

The project transforms raw transaction-level data into customer-level behavioral features and applies two complementary clustering approaches — **K-Means** and **DBSCAN** — to identify distinct purchasing patterns, valuable customer groups, and irregular customer behavior.

---

## Project Overview

Customer behavior is not uniform.

Some customers purchase frequently and spend heavily, while others purchase occasionally or contribute relatively little revenue. Identifying these behavioral patterns can help businesses understand their customer base and design more targeted strategies.

In this project, transactional retail data is transformed into customer-level features based primarily on:

* **Monetary Value** — total amount spent by a customer
* **Frequency** — number of unique invoices associated with a customer

These features are then used to perform unsupervised clustering.

Two clustering approaches are explored:

* **K-Means Clustering**
* **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)**

The project covers the complete workflow:

```text
Data Exploration
      ↓
Data Cleaning
      ↓
Feature Engineering
      ↓
Customer-Level Aggregation
      ↓
Outlier Handling
      ↓
Feature Scaling
      ↓
K-Means Clustering
      ↓
DBSCAN Clustering
      ↓
Cluster Evaluation
      ↓
Customer Segmentation
      ↓
Business Interpretation
```

---

## Dataset

The project uses the **Online Retail II** dataset.

The original dataset contains:

* **525,461 transactions**
* **8 columns**

### Dataset Features

| Feature       | Description                      |
| ------------- | -------------------------------- |
| `Invoice`     | Invoice identifier               |
| `StockCode`   | Product/item identifier          |
| `Description` | Product description              |
| `Quantity`    | Number of items purchased        |
| `InvoiceDate` | Date and time of the transaction |
| `Price`       | Unit price                       |
| `Customer ID` | Customer identifier              |
| `Country`     | Customer's country               |

### Initial Data Quality

The original dataset contained:

* `2,928` missing values in `Description`
* `107,927` missing values in `Customer ID`
* Negative values in `Quantity`
* Negative values in `Price`
* Non-standard invoice identifiers
* Non-standard stock codes
* Administrative and non-product transactions

---

# 1. Data Exploration

The first stage focused on understanding the structure and quality of the dataset.

The analysis included:

* Inspecting the first observations
* Sampling transactions
* Checking dataset dimensions
* Inspecting data types
* Measuring missing values
* Reviewing numerical distributions
* Investigating invoice identifiers
* Investigating unusual stock codes

The initial dataset contained:

```text
525,461 rows × 8 columns
```

---

# 2. Data Cleaning

Because clustering is highly dependent on the quality of the input data, several preprocessing steps were performed.

## 2.1 Invoice Filtering

Invoice identifiers were analyzed to distinguish standard invoices from non-standard transaction records.

The project retained invoices matching the standard six-digit format.

```python
clean_df = clean_df[
    clean_df["Invoice"].str.match(r"^\d{6}$", na=False)
]
```

This reduced the dataset from:

```text
525,461
```

to:

```text
515,252 transactions
```

---

## 2.2 StockCode Analysis

The `StockCode` column was investigated to distinguish actual product transactions from administrative, testing, or non-product records.

Examples of non-standard transaction types identified included:

| Code / Pattern       | Interpretation                    |
| -------------------- | --------------------------------- |
| `DCGS...`            | Special/non-standard transactions |
| `D`                  | Discounts                         |
| `DOT`                | Postage charges                   |
| `M` / `m`            | Manual transactions               |
| `C2`                 | Carriage                          |
| `C3`                 | Rare/non-standard transaction     |
| `BANK CHARGES` / `B` | Bank charges                      |
| `S`                  | Samples                           |
| `TESTXXX`            | Testing records                   |
| `gift_...`           | Gift card-related records         |
| `SP1002`             | Special request item              |
| `AMAZONFEE`          | Fee-related transaction           |
| `ADJUST...`          | Administrative adjustment         |

These records were excluded where appropriate so that the clustering process would focus on actual customer purchasing behavior.

After StockCode filtering:

```text
512,796 transactions
```

remained.

---

## 2.3 Missing Customer IDs

Customer-level clustering requires a valid customer identifier.

Therefore, all transactions without a `Customer ID` were removed.

After the cleaning process:

```text
406,337 transactions
```

remained.

The cleaned dataset contained no missing values in the analyzed features.

---

# 3. Feature Engineering

The original dataset is transaction-level data, while the goal is customer-level segmentation.

Therefore, transaction records were transformed into customer behavioral profiles.

## 3.1 Total Transaction Value

A new feature was created:

```text
Total_value = Quantity × Price
```

This represents the monetary value of each transaction.

---

## 3.2 Customer-Level Aggregation

Transactions were grouped by `Customer ID`.

Two main behavioral features were created:

* **Monetary Value**
* **Frequency**

```python
aggregated_df = clean_df.groupby("Customer ID").agg(
    Monetary_value=("Total_value", "sum"),
    Frequency=("Invoice", "nunique")
)
```

### Feature Definitions

| Feature          | Definition                                           |
| ---------------- | ---------------------------------------------------- |
| `Monetary_value` | Total amount spent by a customer                     |
| `Frequency`      | Number of unique invoices associated with a customer |

This transformed the dataset from:

```text
Transaction-level data
```

into:

```text
Customer-level behavioral data
```

---

# 4. Exploratory Analysis of Customer Behavior

The distributions of:

* Monetary Value
* Frequency

were explored using visualizations such as:

* Histograms
* Box plots
* Scatter plots

The analysis revealed extreme customer profiles with unusually high values.

These customers were treated as VIP/outlier customers and separated from the main clustering analysis so that extreme values would not dominate the clustering process.

---

# 5. Outlier Detection and Handling

The **Interquartile Range (IQR)** method was used to identify extreme values in:

* `Monetary_value`
* `Frequency`

The IQR was calculated as:

```text
IQR = Q3 - Q1
```

The accepted range was defined as:

```text
Lower Bound = Q1 - 1.5 × IQR

Upper Bound = Q3 + 1.5 × IQR
```

Customers outside the accepted range were excluded from the main clustering dataset.

The resulting clustering dataset contained:

```text
3,786 customers
2 behavioral features
```

The extreme VIP customers were kept separately for potential future analysis.

---

# 6. Feature Scaling

Because Monetary Value and Frequency have different numerical scales, feature standardization was performed before clustering.

The project used:

```python
StandardScaler()
```

The standardized features were then used as input for both K-Means and DBSCAN.

This prevents a feature with a larger numerical scale from dominating distance calculations.

---

# 7. K-Means Clustering

## Why K-Means?

K-Means is an unsupervised machine learning algorithm that partitions observations into a predefined number of clusters.

The algorithm attempts to minimize the variation within each cluster by assigning observations to their nearest centroid and repeatedly updating the centroids.

---

## How K-Means Works

```text
1. Choose K
       ↓
2. Initialize centroids
       ↓
3. Assign each point to the nearest centroid
       ↓
4. Recalculate centroids
       ↓
5. Repeat until convergence
```

### Advantages

* Simple and efficient
* Suitable for relatively large datasets
* Easy to interpret
* Works well with relatively compact and separated clusters

### Limitations

* Requires selecting the number of clusters
* Sensitive to initialization
* Less suitable for non-spherical cluster structures
* Can be affected by extreme observations

---

# 8. Selecting the Number of Clusters

Two evaluation methods were used:

* **Elbow Method**
* **Silhouette Score**

The project evaluated:

```text
K = 2 → 11
```

---

## 8.1 Elbow Method

The Elbow Method evaluates the:

**Within-Cluster Sum of Squares (WCSS)**

For every candidate value of `K`, K-Means was fitted and the WCSS was recorded.

The objective is to identify an elbow point where increasing the number of clusters provides diminishing improvements.

---

## 8.2 Silhouette Score

The Silhouette Score evaluates how well observations fit within their assigned cluster compared with neighboring clusters.

The formula is:

```text
S = (b - a) / max(a, b)
```

where:

* `a` = average distance between a point and other points in the same cluster
* `b` = average distance between a point and the nearest neighboring cluster

### Interpretation

| Score         | Interpretation          |
| ------------- | ----------------------- |
| Close to `+1` | Well-separated clusters |
| Around `0`    | Overlapping clusters    |
| Close to `-1` | Poor clustering         |

Higher values indicate better-defined clusters.

---

# 9. Final K-Means Model

After evaluating different values of K, the final K-Means model used:

```python
KMeans(
    n_clusters=4,
    init="k-means++",
    random_state=42
)
```

The final model produced four customer segments.

---

# 10. K-Means Customer Segments

| Cluster | Segment                       |
| ------- | ----------------------------- |
| `0`     | Low-Value Infrequent Shoppers |
| `1`     | High-Value Regular Customers  |
| `2`     | Average Customers             |
| `3`     | Loyal High-Spending Customers |

---

## Cluster 0 — Low-Value Infrequent Shoppers

Customers in this cluster:

* Make relatively few purchases
* Spend relatively little
* May represent one-time or occasional buyers

---

## Cluster 1 — High-Value Regular Customers

Customers in this cluster:

* Have significant monetary value
* Maintain moderate purchasing frequency
* Represent valuable customers with consistent spending behavior

---

## Cluster 2 — Average Customers

Customers in this cluster:

* Have moderate monetary value
* Have moderate purchasing frequency
* Represent a balanced segment of the customer base

---

## Cluster 3 — Loyal High-Spending Customers

Customers in this cluster:

* Spend the highest amounts
* Purchase frequently
* Represent highly valuable and engaged customers

---

# 11. K-Means Visual Analysis

The K-Means results were explored using multiple visualizations.

### Customer Distribution

A scatter plot was used to visualize customer segments according to:

```text
X-axis → Monetary Value
Y-axis → Frequency
```

### Cluster Proportions

A pie chart was used to visualize the proportion of customers in each cluster.

### Cluster Characteristics

Violin plots were used to compare:

* Monetary Value across clusters
* Frequency across clusters

These visualizations helped interpret the behavioral differences between the customer segments.

---

# 12. DBSCAN Clustering

## Why DBSCAN?

DBSCAN was introduced as a complementary density-based clustering approach.

Unlike K-Means, DBSCAN:

* Does not require the number of clusters to be specified beforehand
* Groups observations according to density
* Can identify irregular observations as noise

This makes it useful for investigating customer behavior that does not fit clearly into standard segments.

---

## How DBSCAN Works

DBSCAN relies mainly on two parameters:

### `eps`

Defines the radius of the neighborhood around each point.

### `min_samples`

Defines the minimum number of points required within the neighborhood to form a dense region.

DBSCAN identifies:

* Core points
* Border points
* Noise points

Noise observations receive:

```text
Cluster = -1
```

---

## Advantages

* No need to specify K
* Can identify clusters with arbitrary shapes
* Handles noise explicitly
* Useful for irregular patterns

## Limitations

* `eps` selection can be difficult
* `min_samples` selection can affect the result
* Can struggle with clusters having different densities

---

# 13. DBSCAN Parameter Selection

DBSCAN parameters were explored using:

* `eps`
* `min_samples`
* Silhouette Score

A K-Distance analysis was also considered to help investigate a suitable value for `eps`.

The selected configuration was:

```text
eps = 0.21387755102040817
min_samples = 49
```

The recorded Silhouette Score was approximately:

```text
0.3305233312617535
```

The final DBSCAN model was then fitted using these parameters.

---

# 14. K-Distance Analysis

K-Distance analysis can be used to investigate the neighborhood distance required by DBSCAN.

The purpose is to identify a suitable `eps` value by analyzing distances between observations and their nearest neighbors.

This is important because changing `eps` can significantly affect:

* Number of clusters
* Number of noise observations
* Cluster density
* Overall segmentation structure

---

# 15. DBSCAN Customer Segments

DBSCAN produced four customer clusters in addition to a noise group.

| Cluster | Segment                          |
| ------- | -------------------------------- |
| `-1`    | Irregular Buyers                 |
| `0`     | Low-Value Infrequent             |
| `1`     | Very Low-Value Rare Buyers       |
| `2`     | Moderate-Value Seasonal Shoppers |
| `3`     | Loyal High-Spender               |

---

## Cluster -1 — Irregular Buyers

These observations were classified as noise by DBSCAN.

They represent customers whose purchasing behavior does not fit clearly into a sufficiently dense customer segment.

Some may have inconsistent spending patterns, including relatively high spending combined with irregular purchasing behavior.

---

## Cluster 0 — Low-Value Infrequent

These customers:

* Purchase infrequently
* Spend relatively little
* May represent one-time or disengaged customers

---

## Cluster 1 — Very Low-Value Rare Buyers

These customers:

* Purchase very rarely
* Spend very little
* May represent highly inactive or disengaged customers

---

## Cluster 2 — Moderate-Value Seasonal Shoppers

These customers:

* Have moderate spending
* Purchase relatively infrequently
* May represent occasional or seasonal shoppers

---

## Cluster 3 — Loyal High-Spender

These customers:

* Spend heavily
* Purchase frequently
* Represent highly valuable repeat customers

---

# 16. DBSCAN Visual Analysis

DBSCAN results were explored using:

* Cluster scatter plots
* Cluster distribution charts
* Monetary Value violin plots
* Frequency violin plots

The `-1` noise group was preserved in the analysis to distinguish irregular customers from the main density-based segments.

---

# 17. K-Means vs DBSCAN

The two algorithms provide different perspectives on customer behavior.

| Aspect             | K-Means                              | DBSCAN                            |
| ------------------ | ------------------------------------ | --------------------------------- |
| Approach           | Centroid-based                       | Density-based                     |
| Number of clusters | Must be selected                     | Not required beforehand           |
| Noise detection    | No explicit noise class              | Yes                               |
| Main parameters    | `K`                                  | `eps`, `min_samples`              |
| Main strength      | Clear segmentation                   | Dense groups + irregular behavior |
| Main limitation    | Sensitive to cluster structure and K | Sensitive to density parameters   |

### K-Means Perspective

K-Means provides a clear four-segment customer structure based on similarity to cluster centroids.

### DBSCAN Perspective

DBSCAN provides an alternative segmentation based on density and additionally identifies irregular customers as noise.

The comparison demonstrates how different assumptions about cluster structure can lead to different interpretations of customer behavior.

---

# 18. Customer Label Comparison

The resulting customer labels from both algorithms were compared to investigate how the customer population was distributed differently under:

* K-Means segmentation
* DBSCAN segmentation

This comparison helps demonstrate that clustering results depend on the underlying assumptions of the algorithm being used.

---

# 19. Business Interpretation

The numerical cluster labels were translated into meaningful customer profiles.

The analysis identified groups representing:

* Low-value infrequent customers
* Very low-value rare buyers
* Average customers
* Regular high-value customers
* Loyal high-spending customers
* Moderate-value seasonal shoppers
* Irregular purchasing behavior

These customer profiles could potentially support:

### Customer Retention

Identifying valuable customers and maintaining their engagement.

### Re-Engagement

Targeting customers with low frequency or low spending.

### Loyalty Programs

Focusing on highly engaged and high-spending customers.

### Customer Profiling

Understanding different purchasing patterns across the customer base.

### Irregular Behavior Analysis

Investigating DBSCAN noise observations separately instead of forcing them into a predefined customer group.

---

# 20. Key Insights

### 1. Transactional data needs transformation

Raw transaction-level data is not directly suitable for customer segmentation.

It must first be transformed into customer-level behavioral features.

### 2. Monetary Value and Frequency provide useful customer behavior signals

These features allow customers to be compared according to:

* How much they spend
* How frequently they purchase

### 3. Outliers can strongly affect clustering

Extreme VIP customers were separated from the main clustering analysis so that they would not dominate the learned customer structure.

### 4. K-Means provides structured segmentation

K-Means produced four interpretable customer groups.

### 5. DBSCAN provides a different perspective

DBSCAN identifies dense groups while also detecting irregular customers as noise.

### 6. Cluster interpretation matters

The objective is not only to produce numerical cluster labels.

The clusters were translated into meaningful customer profiles that can be understood from a business perspective.

---

# 21. Complete Technical Workflow

```text
Online Retail II Dataset
        │
        ▼
Data Exploration
        │
        ├── Dataset Shape
        ├── Data Types
        ├── Missing Values
        ├── Invoice Analysis
        └── StockCode Analysis
        │
        ▼
Data Cleaning
        │
        ├── Invoice Filtering
        ├── StockCode Filtering
        └── Missing Customer IDs
        │
        ▼
Feature Engineering
        │
        ├── Total_value
        ├── Monetary_value
        └── Frequency
        │
        ▼
Customer-Level Dataset
        │
        ▼
Outlier Detection
        │
        └── IQR Method
        │
        ▼
Feature Scaling
        │
        └── StandardScaler
        │
        ├───────────────────────┐
        ▼                       ▼
     K-Means                 DBSCAN
        │                       │
        ├── WCSS                ├── eps
        ├── Elbow Method        ├── min_samples
        ├── Silhouette Score    ├── K-Distance
        └── K = 4               └── Noise Detection
        │                       │
        ▼                       ▼
 Customer Segments       Customer Segments
        │                       │
        └───────────┬───────────┘
                    ▼
           Comparative Analysis
                    │
                    ▼
           Business Interpretation
```

---

# 22. Technologies

### Programming Language

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn
* Plotly

### Machine Learning

* Scikit-learn
* K-Means
* DBSCAN
* StandardScaler
* Silhouette Score

### Environment

* Jupyter Notebook
* Kaggle

---

# 23. Project Structure

```text
customer-segmentation-clustering/
│
├── customer-segmentation-using-k-means-dbscan.ipynb
│
├── README.md
│
└── requirements.txt
```

The repository can later be expanded with:

```text
customer-segmentation-clustering/
│
├── notebook/
│   └── customer-segmentation-using-k-means-dbscan.ipynb
│
├── images/
│   ├── elbow-method.png
│   ├── silhouette-score.png
│   ├── kmeans-clusters.png
│   └── dbscan-clusters.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 24. How to Run

Clone the repository:

```bash
git clone <repository-url>
```

Move into the project directory:

```bash
cd customer-segmentation-clustering
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter notebook
```

Open the project notebook and run the analysis.

### Dataset

The Online Retail II dataset is not included directly in this repository.

Download the dataset from its original source and update the dataset path in the notebook according to your environment.

---

# 25. Requirements

The main libraries used in this project are:

```text
numpy
pandas
matplotlib
seaborn
plotly
scikit-learn
openpyxl
```

---

# 26. Notebook Contents

The complete notebook includes:

* Dataset exploration
* Data quality analysis
* Missing-value analysis
* Invoice analysis
* StockCode investigation
* Data cleaning
* Feature engineering
* Transaction value calculation
* Customer aggregation
* Monetary Value analysis
* Frequency analysis
* Distribution analysis
* Outlier detection
* IQR-based outlier handling
* Feature scaling
* K-Means experiments
* WCSS analysis
* Elbow Method
* Silhouette Score
* Final K-Means model
* Cluster interpretation
* Customer visualization
* DBSCAN
* K-Distance analysis
* DBSCAN parameter tuning
* Noise detection
* DBSCAN segmentation
* Cluster visualization
* K-Means / DBSCAN comparison
* Business interpretation

---

# 27. Future Improvements

Potential extensions of this project include:

* Adding **Recency** to create a complete RFM segmentation
* Investigating the excluded VIP customers separately
* Comparing additional clustering algorithms
* Performing cluster stability analysis
* Exploring different feature combinations
* Adding country-level behavioral analysis
* Adding product-level customer features
* Building detailed customer profiles
* Connecting customer segments to measurable business outcomes
* Developing an interactive customer segmentation dashboard

---

# 28. Conclusion

This project demonstrates an end-to-end application of unsupervised machine learning to real-world transactional retail data.

The workflow moves from:

```text
Raw Transactions
      ↓
Data Cleaning
      ↓
Feature Engineering
      ↓
Customer-Level Representation
      ↓
Outlier Handling
      ↓
Feature Scaling
      ↓
Clustering
      ↓
Evaluation
      ↓
Customer Segmentation
      ↓
Business Interpretation
```

Two complementary approaches were explored.

**K-Means** produced four structured customer segments based on similarity in purchasing behavior.

**DBSCAN** provided a density-based perspective and additionally identified irregular customers as noise.

The project demonstrates how machine learning can be used not only to build models, but also to transform raw transactional data into interpretable behavioral insights.

---

## Author

**Rahma Mohamed**

Data Science · Machine Learning · Artificial Intelligence

LinkedIn:
https://www.linkedin.com/in/rahma-mohamed-30a971302/

Kaggle:
https://www.kaggle.com/rahmamohamedsayd
