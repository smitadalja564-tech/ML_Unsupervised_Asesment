# ==========================================================
# SECTION C - MINI CAPSTONE PROJECT
# Food Delivery Customer Intelligence System
# ==========================================================

print("\n")
print("=" * 70)
print("SECTION C - MINI CAPSTONE PROJECT")
print("=" * 70)

# Statistical Dataset

summary_df = pd.DataFrame({
    "delivery_time": np.random.randint(20, 90, 100),
    "order_value": np.random.randint(100, 1200, 100)
})

# Customer Dataset for Clustering

customer_data = customers.copy()

# Random Forest already trained in Task 3
trained_model = model


def view_statistical_summary():

    print("\nSTATISTICAL SUMMARY")
    print("-" * 40)

    for col in ["delivery_time", "order_value"]:

        mean_val = summary_df[col].mean()
        median_val = summary_df[col].median()
        std_val = summary_df[col].std()

        print(f"\nColumn : {col}")
        print(f"Mean   : {mean_val:.2f}")
        print(f"Median : {median_val:.2f}")
        print(f"Std Dev: {std_val:.2f}")

        if mean_val > median_val:
            print("Skew   : Right Skewed")
        elif mean_val < median_val:
            print("Skew   : Left Skewed")
        else:
            print("Skew   : Symmetrical")


def predict_cancellation():

    print("\nPREDICT CANCELLATION RISK")
    print("-" * 40)

    try:

        order_value = float(
            input("Enter Order Value: ")
        )

        distance = float(
            input(
                "Enter Delivery Distance (KM): "
            )
        )

        rating = float(
            input(
                "Enter Restaurant Rating (1-5): "
            )
        )

        if order_value <= 0:
            raise ValueError

        if distance <= 0:
            raise ValueError

        if rating < 1 or rating > 5:
            raise ValueError

        test_data = pd.DataFrame({
            "order_value": [order_value],
            "delivery_distance_km": [distance],
            "hour_of_day": [12],
            "restaurant_rating": [rating]
        })

        probability = trained_model.predict_proba(
            test_data
        )[0][1]

        prediction = trained_model.predict(
            test_data
        )[0]

        if prediction == 1:
            print(
                "\nResult : HIGH CANCELLATION RISK"
            )
        else:
            print(
                "\nResult : LOW CANCELLATION RISK"
            )

        print(
            f"Probability : {probability:.2%}"
        )

    except:

        print(
            "Error: Please enter valid numeric values."
        )


def run_customer_segmentation():

    print("\nCUSTOMER SEGMENTATION")
    print("-" * 40)

    segmentation_model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    cluster_labels = segmentation_model.fit_predict(
        X_scaled
    )

    customer_data["Cluster"] = cluster_labels

    print("\nCluster Sizes")

    print(
        customer_data["Cluster"]
        .value_counts()
        .sort_index()
    )

    print("\nCluster Centroids")

    centroids = pd.DataFrame(
        segmentation_model.cluster_centers_,
        columns=[
            "monthly_orders",
            "avg_order_value",
            "avg_delivery_rating"
        ]
    )

    print(
        centroids.round(2)
    )


while True:

    print("\n")
    print("=" * 70)
    print("FOOD DELIVERY CUSTOMER INTELLIGENCE SYSTEM")
    print("=" * 70)

    print("1. View Statistical Summary")
    print("2. Predict Cancellation Risk")
    print("3. Run Customer Segmentation")
    print("4. Exit")

    choice = input(
        "\nEnter Choice (1-4): "
    )

    if choice == "1":

        view_statistical_summary()

    elif choice == "2":

        predict_cancellation()

    elif choice == "3":

        run_customer_segmentation()

    elif choice == "4":

        print("\nProgram Closed.")
        break

    else:

        print(
            "Invalid Choice. Please enter 1-4."
        )