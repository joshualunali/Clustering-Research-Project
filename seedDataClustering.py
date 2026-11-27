import numpy as np
import sklearn as sk
import matplotlib.pyplot as plt
import pandas as pd

fullData = pd.read_csv("seeds_dataset.txt", sep=r"\s+", header=None, names=["area", "perimeter" ,"compactness", "length", "width", "asymmetry", "groove_length", "variety"])
X = fullData.drop(columns=["variety", "asymmetry"])
y = fullData["variety"]

scaler = sk.preprocessing.StandardScaler()
scaledX = scaler.fit_transform(X)

pca = sk.decomposition.PCA(n_components=2)
X_pca = pca.fit_transform(scaledX)

pcawcss = []
pcasilhouettes = []
pcacm = []

wcss = []
silhouettes = []
cm = []

for i in range(0,10):
    kmeans = sk.cluster.KMeans(n_clusters=3)
    cluster_labels = kmeans.fit_predict(X_pca)
    pcacm.append (sk.metrics.cluster.contingency_matrix(y, cluster_labels))
    pcawcss.append(kmeans.inertia_)
    pcasilhouettes.append(sk.metrics.silhouette_score(X, cluster_labels))
    
for i in range(0,10):
    kmeans = sk.cluster.KMeans(n_clusters=3)
    cluster_labels = kmeans.fit_predict(X)
    cm.append (sk.metrics.cluster.contingency_matrix(y, cluster_labels))
    wcss.append(kmeans.inertia_)
    silhouettes.append(sk.metrics.silhouette_score(X, cluster_labels))
    
print("PCA contingency matrices:")
for matrix in pcacm:
    print(f"{matrix}\n")
print("\nPCA score values:")
for score in pcawcss:
    print(f"{score}")
print("\nPCA Silhouette Scores")
for silhouette in pcasilhouettes:
    print(f"{silhouette}")

print("\nNon-PCA contingency matrices:")
for matrix in cm:
    print(f"{matrix}\n")
print("\nNon-PCA score values:")
for score in wcss:
    print(f"{score}")
print("\nNon-PCA Silhouette Scores")
for silhouette in silhouettes:
    print(f"{silhouette}")

# fig = plt.figure()
# colours=["red","green","blue"]
# markers = ['o', 'x', '^']
# for i in range(0, X_pca.shape[0]):
#     plt.scatter(X_pca[i][0], X_pca[i][1], marker = markers[y[i]-1], color = colours[cluster_labels[i]])
# plt.show()

