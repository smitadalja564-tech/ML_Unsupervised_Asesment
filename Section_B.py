# ==========================================================
# DATA SCIENCE M7-A1
# SECTION B - PRACTICAL CODING TASKS
# ==========================================================

import statistics
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==========================================================
# TASK 1
# Delivery Time Statistical Profiler
# ==========================================================

print("\n")
print("=" * 70)
print("TASK 1 - DELIVERY TIME STATISTICAL PROFILER")
print("=" * 70)

delivery_times = [
    22, 24, 25, 26, 27,
    28, 29, 30, 31, 32,
    33, 34, 35, 36, 38,
    80, 95, 110
]

mean_val = statistics.mean(delivery_times)
median_val = statistics.median(delivery_times)
mode_val = statistics.mode(delivery_times)
variance_val = statistics.variance(delivery_times)
std_val = statistics.stdev(delivery_times)

print(f"Mean                : {mean_val:.2f}")
print(f"Median              : {median_val}")
print(f"Mode                : {mode_val}")
print(f"Variance            : {variance_val:.2f}")
print(f"Standard Deviation  : {std_val:.2f}")

if mean_val > median_val:
    skew_direction = "Right Skewed"
elif mean_val < median_val:
    skew_direction = "Left Skewed"
else:
    skew_direction = "Approximately Symmetrical"

print("\nDistribution Analysis")
print("---------------------------")
print("Skewness Direction :", skew_direction)

# ==========================================================
# TASK 2
# Order Dataset Preprocessor
# ==========================================================

print("\n")
print("=" * 70)
print("TASK 2 - ORDER DATASET PREPROCESSOR")
print("=" * 70)

data = {
    "order_id":[1,2,3,4,5,6,7,8,9,10,11,12],

    "restaurant_rating":[
        4.5,np.nan,4.0,3.8,4.2,np.nan,
        4.7,3.9,4.3,4.1,4.6,4.0
    ],

    "payment_method":[
        "Cash","Card","Wallet","Cash",
        "Card","Wallet","Cash","Card",
        "Wallet","Cash","Card","Wallet"
    ],

    "cuisine_type":[
        "Indian","Chinese","Italian",
        "Fast Food","Indian","Chinese",
        "Italian","Fast Food","Indian",
        "Chinese","Italian","Fast Food"
    ],

    "order_value":[
        220,450,310,540,290,330,
        610,480,260,390,520,410
    ]
}

df = pd.DataFrame(data)

df["restaurant_rating"] = df[
    "restaurant_rating"
].fillna(
    df["restaurant_rating"].mean()
)

print("Missing Values Check")
print(df.isnull().sum())

df = pd.get_dummies(
    df,
    columns=[
        "payment_method",
        "cuisine_type"
    ]
)

scaler = MinMaxScaler()

df[
    ["restaurant_rating","order_value"]
] = scaler.fit_transform(
    df[
        ["restaurant_rating","order_value"]
    ]
)

print("\nFinal Preprocessed Dataset")
print(df)

# ==========================================================
# TASK 3
# Order Cancellation Classifier
# ==========================================================

print("\n")
print("=" * 70)
print("TASK 3 - ORDER CANCELLATION CLASSIFIER")
print("=" * 70)

np.random.seed(42)

records = []

for i in range(150):

    order_value = np.random.randint(
        100,
        1000
    )

    distance = np.random.uniform(
        1,
        20
    )

    hour = np.random.randint(
        0,
        24
    )

    rating = np.random.uniform(
        2.5,
        5.0
    )

    cancelled = np.random.choice(
        [0,1],
        p=[0.78,0.22]
    )

    records.append([
        order_value,
        distance,
        hour,
        rating,
        cancelled
    ])

orders = pd.DataFrame(
    records,
    columns=[
        "order_value",
        "delivery_distance_km",
        "hour_of_day",
        "restaurant_rating",
        "cancelled"
    ]
)

X = orders.drop(
    "cancelled",
    axis=1
)

y = orders["cancelled"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

model = RandomForestClassifier(
    random_state=42
)

model.fit(
    X_train,
    y_train
)

predictions = model.predict(
    X_test
)

print("\nClassification Report")
print(
    classification_report(
        y_test,
        predictions
    )
)

cm = confusion_matrix(
    y_test,
    predictions
)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix")
print(cm)

print("\nTP =", tp)
print("TN =", tn)
print("FP =", fp)
print("FN =", fn)

# ==========================================================
# TASK 4
# Customer Segmentation
# ==========================================================

print("\n")
print("=" * 70)
print("TASK 4 - CUSTOMER SEGMENTATION")
print("=" * 70)

np.random.seed(42)

customers = pd.DataFrame({

    "monthly_orders":
    np.random.randint(
        1,
        35,
        150
    ),

    "avg_order_value":
    np.random.uniform(
        150,
        1200,
        150
    ),

    "avg_delivery_rating":
    np.random.uniform(
        1,
        5,
        150
    )

})

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    customers
)

inertia = []

for k in range(2,10):

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    km.fit(X_scaled)

    inertia.append(
        km.inertia_
    )

plt.figure(figsize=(7,5))

plt.plot(
    range(2,10),
    inertia,
    marker="o"
)

plt.title(
    "Elbow Method"
)

plt.xlabel("K")
plt.ylabel("Inertia")

plt.grid(True)

plt.show()

optimal_k = 3

final_model = KMeans(
    n_clusters=optimal_k,
    random_state=42,
    n_init=10
)

customers["Cluster"] = final_model.fit_predict(
    X_scaled
)

print("\nCluster Counts")
print(
    customers["Cluster"]
    .value_counts()
)

pca = PCA(
    n_components=2
)

pca_data = pca.fit_transform(
    X_scaled
)

plt.figure(figsize=(8,6))

for cluster in sorted(
    customers["Cluster"].unique()
):

    subset = customers[
        customers["Cluster"] == cluster
    ]

    plt.scatter(
        pca_data[
            subset.index,
            0
        ],
        pca_data[
            subset.index,
            1
        ],
        label=f"Cluster {cluster}"
    )

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.title(
    "Customer Segments Using PCA"
)

plt.legend()

plt.show()

print("\nTask 4 Completed")

print("\n")
print("=" * 70)
print("SECTION B COMPLETED SUCCESSFULLY")
print("=" * 70)