# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python (ML_python_312)
#     language: python
#     name: ml_python_312
# ---

# %% [markdown]
# # 3 SVD and k-means

# %%
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# %load_ext autoreload
# %autoreload 2
from a03_helper import *

# %%
# Cluster the normalized climate data into 5 clusters using k-means and store
# the vector giving the cluster labels for each location.
# Added: seed the existing fit for reproducible cluster assignments.
np.random.seed(0)
X_clusters = KMeans(5).fit(X).labels_

# %% [markdown]
# ## 3a

# %%
# Plot the results to the map: use the cluster labels to give the color to each
# point.
plot_xy(lon, lat, X_clusters)

# Added: summarize standardized climate-feature groups to support interpretation.
cluster_means = X.groupby(X_clusters).mean()
feature_blocks = {
    "minimum temperature": [c for c in X.columns if c.startswith("min")],
    "maximum temperature": [c for c in X.columns if c.startswith("max")],
    "average temperature": [c for c in X.columns if c.startswith("avg")],
    "rainfall": [c for c in X.columns if c.startswith("rain")],
}
cluster_profile = pd.DataFrame(
    {name: cluster_means[columns].mean(axis=1) for name, columns in feature_blocks.items()}
)
cluster_profile.index.name = "cluster"
print("Mean standardized climate-feature groups by cluster:")
print(cluster_profile.round(2).to_string())

# %% [markdown]
# ## 3b

# %%
# YOUR PART HERE

# Added: compute the SVD locally so this task works in a fresh kernel.
U, s, Vt = svd(X, full_matrices=False)
plot_xy(U[:, 0], U[:, 1], X_clusters, s=6)
plt.xlabel("First left singular-vector coordinate")
plt.ylabel("Second left singular-vector coordinate")
plt.title("Five-cluster labels in the first two left singular vectors")
plt.show()

# %% [markdown]
# ## 3c

# %%
# Compute the PCA scores, store in S_PCA (of shape N x Z)
Z = 2
# YOUR PART HERE

# Added: form PCA scores solely from the SVD of the centered, z-scored X.
# The original following cell retains its Z=2 comparison; maps below show Z=1 and Z=3.
pca_cluster_labels = {}
for Z_value in (1, 2, 3):
    scores = U[:, :Z_value] * s[:Z_value]
    labels = KMeans(5, random_state=0).fit(scores).labels_
    labels = match_categories(X_clusters, labels)
    pca_cluster_labels[Z_value] = labels
    agreement = np.mean(labels == X_clusters)
    print(f"Z={Z_value}: label agreement after matching = {agreement:.3f}")

S_PCA = U[:, :Z] * s[:Z]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for axis, Z_value in zip(axes, (1, 3)):
    plot_xy(lon, lat, pca_cluster_labels[Z_value], axis=axis, s=5)
    axis.set_title(f"PCA scores (Z={Z_value})")
    axis.set_xlabel("longitude")
    axis.set_ylabel("latitude")
plt.tight_layout()
plt.show()

# Seed the lecturer-provided Z=2 fit below to match the fixed-seed comparisons above.
np.random.seed(0)

# %%
# cluster and visualize
S_PCA_clusters = KMeans(5).fit(S_PCA).labels_
# match clusters as well as possible (try without)
S_PCA_clusters = match_categories(X_clusters, S_PCA_clusters)
nextplot()
axs = plt.gcf().subplots(1, 2)
plot_xy(lon, lat, X_clusters, axis=axs[0])
axs[0].set_title("Original data")
plot_xy(lon, lat, S_PCA_clusters, axis=axs[1])
axs[1].set_title(f"PCA $(Z={Z}$)")
plt.show()
