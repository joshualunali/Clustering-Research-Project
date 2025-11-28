import numpy
import sklearn as sk
import matplotlib.pyplot as plt
import pandas as pd

fullData = pd.read_csv("seeds_dataset.txt", sep=r"\s+", header=None, names=["area", "perimeter" ,"compactness", "length", "width", "asymmetry", "groove_length", "variety"])
X = fullData.drop(columns=["variety"])
y = fullData["variety"]

scaler = sk.preprocessing.StandardScaler()
scaledX = scaler.fit_transform(X)

pca = sk.decomposition.PCA(n_components=2)
X_pca = pca.fit_transform(scaledX)

kmeans = sk.cluster.KMeans(n_clusters=3)
cluster_labels = kmeans.fit_predict(X_pca)



cm = sk.metrics.cluster.contingency_matrix(y, cluster_labels)

print("Contingency Matrix:")
print(cm)
print("Rows = true classes (1,2,3)")
print("Cols = predicted clusters (0,1,2)")


fig = plt.figure()
colours=["red","green","blue"]
markers = ['o', 'x', '^']
for i in range(0, X_pca.shape[0]):
    plt.scatter(X_pca[i][0], X_pca[i][1], marker = markers[y[i]-1], color = colours[cluster_labels[i]])
plt.show()
