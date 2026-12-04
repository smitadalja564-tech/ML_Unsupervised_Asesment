# ==========================================================
# DATA SCIENCE M7-A1
# SECTION A - CONCEPT APPLICATION
# ==========================================================

print("=" * 70)
print("SECTION A - QUESTION 1")
print("=" * 70)

print("""
The mean is misleading because a few delivery times above
90 minutes increase the average significantly.

Most deliveries are completed within 25-30 minutes, so the
mean does not represent the experience of most customers.

The median is the better measure because it is less affected
by extreme values.

The distribution is positively skewed (right-skewed).

Characteristics:
1. Mean > Median
2. Long right tail
3. Few extreme delivery times

Therefore, median should be used as the typical delivery time.
""")

print("=" * 70)
print("SECTION A - QUESTION 2")
print("=" * 70)

fraud = 0.05
legitimate = 0.95

flag_given_fraud = 0.90
flag_given_legitimate = 0.08

flagged = (
    flag_given_fraud * fraud
) + (
    flag_given_legitimate * legitimate
)

posterior = (
    flag_given_fraud * fraud
) / flagged

print(f"Prior Probability P(Fraud): {fraud}")
print(f"Likelihood P(Flagged|Fraud): {flag_given_fraud}")

print(f"\nProbability of Flagged Order: {flagged:.4f}")

print(
    f"Posterior P(Fraud|Flagged): "
    f"{posterior:.4f}"
)

print(
    f"Actual Fraud Probability: "
    f"{posterior*100:.2f}%"
)

print("""
Explanation:

Many people expect the answer to be close to 90%.

However, only 5% of all orders are fraudulent.
Because fraud is rare, many flagged orders are
actually false positives.

Therefore, the final probability is about 37.19%.
""")

print("=" * 70)
print("SECTION A - QUESTION 3")
print("=" * 70)

print("""
Problem 1: Missing Values

The restaurant_rating feature contains missing values.

Solution:
Use Mean Imputation

Example:
df["restaurant_rating"].fillna(
    df["restaurant_rating"].mean()
)

Reason:
Missing values reduce data quality and can lead
to poor generalization.

--------------------------------------------------
Problem 2: Categorical Features

payment_method and cuisine_type are text data.

Solution:
One-Hot Encoding

Example:
pd.get_dummies()

Reason:
Machine Learning algorithms require numerical input.
Encoding converts text categories into usable features.

Both preprocessing steps help reduce overfitting and
improve model performance on unseen data.
""")

print("=" * 70)
print("SECTION A - QUESTION 4")
print("=" * 70)

total_fraud = 500
detected_fraud = 420

recall = detected_fraud / total_fraud

print(
    f"Recall = {detected_fraud}/{total_fraud}"
)

print(
    f"Recall = {recall:.2f}"
)

print(
    f"Recall Percentage = "
    f"{recall*100:.2f}%"
)

print("""
Accuracy is misleading because only 1% of orders are fraud.

A model can achieve high accuracy simply by predicting
most orders as legitimate.

The best metric is Recall.

Recall Formula:

Recall = TP / (TP + FN)

The finance team should choose Model B because it
detects 84% of fraudulent orders.

Model B minimizes undetected fraud.
""")

print("=" * 70)
print("SECTION A - QUESTION 5")
print("=" * 70)

print("""
Comparison:

K-Means
--------
Advantages:
- Fast
- Scales well to large datasets
- Works well with similar-density clusters
- Suitable for 80,000 customers

DBSCAN
--------
Advantages:
- Detects outliers automatically
- Handles irregular cluster shapes

Recommendation:
Use K-Means

Reason:
The data naturally forms 3-4 groups,
cluster densities are similar,
and there are very few outliers.

Limitation:
K-Means requires the value of K to be chosen
before training.
""")

print("=" * 70)
print("SECTION A - QUESTION 6")
print("=" * 70)

print("""
PCA (Principal Component Analysis) helps reduce
the number of features before K-Means clustering.

Benefits:
- Faster training
- Less computation
- Easier visualization
- Removes redundancy from correlated features

PCA creates Principal Components that capture
the maximum variance in the data.

Trade-Off:
Retaining too many components reduces the benefit
of dimensionality reduction.

Retaining too few components may lose important
information.

Explained Variance Ratio:
Used to determine how many components should
be retained.

A common practice is to keep enough components
to preserve 90% to 95% of total variance.
""")

print("=" * 70)
print("SECTION A COMPLETED")
print("=" * 70)