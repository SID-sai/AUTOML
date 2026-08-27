import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, estimate_bandwidth
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

import datapreprocessing_v2 as datapreprocessing

# NOTE: clustering has no y - datapreprocessing_copy.py only produces x_train/x_test
# when task=="clustering", so this file only ever needs the x side.
x_train = datapreprocessing.x_train
x_test = datapreprocessing.x_test


def get_clustering_models():

    results = {}

    # 1. KMeans
    k_range = range(2, min(11, len(x_train)))
    best_k_kmeans = None
    best_kmeans_model = None
    best_labels_kmeans = None
    best_silhouette_kmeans = float("-inf")
    for k in k_range:
        kmeans_model = KMeans(n_clusters=k, random_state=1, n_init=10)
        labels_kmeans = kmeans_model.fit_predict(x_train)

        score_kmeans = silhouette_score(x_train, labels_kmeans)

        if score_kmeans > best_silhouette_kmeans:
            best_silhouette_kmeans = score_kmeans
            best_k_kmeans = k
            best_kmeans_model = kmeans_model
            best_labels_kmeans = labels_kmeans

    print("KMeans")
    print(f"  best k = {best_k_kmeans}")
    print(f"  Silhouette Score: {best_silhouette_kmeans}")

    results["KMeans"] = {
        "model": best_kmeans_model, "n_clusters": best_k_kmeans,
        "silhouette_score": best_silhouette_kmeans, "labels": best_labels_kmeans
    }

    # 2. Agglomerative Clustering
    best_k_agg = None
    best_agg_model = None
    best_labels_agg = None
    best_silhouette_agg = float("-inf")
    for k in k_range:
        agg_model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        labels_agg = agg_model.fit_predict(x_train)

        score_agg = silhouette_score(x_train, labels_agg)

        if score_agg > best_silhouette_agg:
            best_silhouette_agg = score_agg
            best_k_agg = k
            best_agg_model = agg_model
            best_labels_agg = labels_agg

    print("Agglomerative Clustering")
    print(f"  best k = {best_k_agg}")
    print(f"  Silhouette Score: {best_silhouette_agg}")

    results["Agglomerative Clustering"] = {
        "model": best_agg_model, "n_clusters": best_k_agg,
        "silhouette_score": best_silhouette_agg, "labels": best_labels_agg
    }

    # 3. DBSCAN
    # Rule of thumb: min_samples ~ 2 * number_of_features
    min_samples_dbscan = 2 * x_train.shape[1]

    neighbors = NearestNeighbors(n_neighbors=min_samples_dbscan)
    neighbors_fit = neighbors.fit(x_train)
    distances, _ = neighbors_fit.kneighbors(x_train)

    # sort distances to identify the knee point programmatically, then sweep a
    # range of percentiles around it since the 85th percentile alone doesn't
    # always land on a valid (non-degenerate) clustering for every dataset
    k_distances = np.sort(distances[:, -1])
    eps_candidates = [float(np.percentile(k_distances, p)) for p in [70, 75, 80, 85, 90, 95]]

    best_eps_dbscan = None
    best_dbscan_model = None
    best_labels_dbscan = None
    best_silhouette_dbscan = float("-inf")
    for eps in eps_candidates:
        dbscan_model = DBSCAN(eps=eps, min_samples=min_samples_dbscan)
        labels_dbscan = dbscan_model.fit_predict(x_train)

        # silhouette_score needs at least 2 clusters and can't handle a dataset
        # that's entirely noise (-1), so skip degenerate eps values instead of crashing
        n_clusters_found = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
        if n_clusters_found < 2:
            continue

        score_dbscan = silhouette_score(x_train, labels_dbscan)

        if score_dbscan > best_silhouette_dbscan:
            best_silhouette_dbscan = score_dbscan
            best_eps_dbscan = eps
            best_dbscan_model = dbscan_model
            best_labels_dbscan = labels_dbscan

    print("DBSCAN")
    print(f"  best eps = {best_eps_dbscan}, min_samples = {min_samples_dbscan}")
    print(f"  Silhouette Score: {best_silhouette_dbscan}")

    results["DBSCAN"] = {
        "model": best_dbscan_model, "eps": best_eps_dbscan, "min_samples": min_samples_dbscan,
        "silhouette_score": best_silhouette_dbscan, "labels": best_labels_dbscan
    }

    # 4. Mean Shift
    quantile_candidates = [0.1, 0.15, 0.2, 0.25, 0.3]
    best_quantile_ms = None
    best_ms_model = None
    best_labels_ms = None
    best_silhouette_ms = float("-inf")
    for q in quantile_candidates:
        bandwidth = estimate_bandwidth(x_train, quantile=q, random_state=1)
        if bandwidth <= 0:
            continue

        ms_model = MeanShift(bandwidth=bandwidth)
        labels_ms = ms_model.fit_predict(x_train)

        n_clusters_found = len(set(labels_ms))
        if n_clusters_found < 2:
            continue

        score_ms = silhouette_score(x_train, labels_ms)

        if score_ms > best_silhouette_ms:
            best_silhouette_ms = score_ms
            best_quantile_ms = q
            best_ms_model = ms_model
            best_labels_ms = labels_ms

    print("Mean Shift")
    print(f"  best quantile = {best_quantile_ms}")
    print(f"  Silhouette Score: {best_silhouette_ms}")

    results["Mean Shift"] = {
        "model": best_ms_model, "quantile": best_quantile_ms,
        "silhouette_score": best_silhouette_ms, "labels": best_labels_ms
    }

    # 5. Gaussian Mixture Model
    best_k_gmm = None
    best_gmm_model = None
    best_labels_gmm = None
    best_silhouette_gmm = float("-inf")
    for k in k_range:
        gmm_model = GaussianMixture(n_components=k, random_state=1)
        labels_gmm = gmm_model.fit_predict(x_train)

        score_gmm = silhouette_score(x_train, labels_gmm)

        if score_gmm > best_silhouette_gmm:
            best_silhouette_gmm = score_gmm
            best_k_gmm = k
            best_gmm_model = gmm_model
            best_labels_gmm = labels_gmm

    print("Gaussian Mixture Model")
    print(f"  best n_components = {best_k_gmm}")
    print(f"  Silhouette Score: {best_silhouette_gmm}")

    results["Gaussian Mixture Model"] = {
        "model": best_gmm_model, "n_components": best_k_gmm,
        "silhouette_score": best_silhouette_gmm, "labels": best_labels_gmm
    }

    # ---------------------------------------------------------
    # Plot all 5 models side by side so you can visually compare them
    # ---------------------------------------------------------
    plot_all_clusters(results, x_train)

    return results


def plot_all_clusters(results, x_train):
    # x_train can have any number of features depending on the dataset - we can only
    # ever draw 2 axes on a screen, so if there are more than 2 features, compress
    # down to the 2 directions that capture the most variance (PCA) just for plotting.
    # NOTE: this compression is only for the picture - silhouette_score up above was
    # computed on the real, full-dimensional data, so trust the score over the plot
    # when they seem to disagree.
    if x_train.shape[1] > 2:
        x_plot = PCA(n_components=2, random_state=1).fit_transform(x_train)
        x_label, y_label = "PCA Component 1", "PCA Component 2"
    else:
        x_plot = x_train
        x_label, y_label = "Feature 1", "Feature 2"

    model_names = list(results.keys())
    fig, axes = plt.subplots(1, len(model_names), figsize=(6 * len(model_names), 5))

    for ax, model_name in zip(axes, model_names):
        labels = results[model_name]["labels"]

        if labels is None:
            # this model never found a valid clustering (e.g. DBSCAN/Mean Shift
            # skipped every candidate parameter) - nothing to plot
            ax.set_title(f"{model_name}\n(no valid clustering found)")
            continue

        unique_labels = np.unique(labels)
        for cluster_id in unique_labels:
            mask = labels == cluster_id
            if cluster_id == -1:
                # -1 is DBSCAN's label for noise points (didn't fit into any cluster)
                ax.scatter(x_plot[mask, 0], x_plot[mask, 1], s=30, c="black", label="Noise")
            else:
                ax.scatter(x_plot[mask, 0], x_plot[mask, 1], s=30, label=f"Cluster {cluster_id}")

        score = results[model_name]["silhouette_score"]
        ax.set_title(f"{model_name}\nSilhouette: {score:.3f}")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.show()
