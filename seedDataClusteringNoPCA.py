import numpy
import sklearn as sk
import matplotlib.pyplot as plt
import pandas as pd

fullData = pd.read_csv("seeds_dataset.txt", sep=r"\s+", header=None, names=["area", "perimeter" ,"compactness", "length", "width", "asymmetry", "groove_length", "variety"])
X = fullData.drop(columns=["variety"])
y = fullData["variety"]

scaler = sk.preprocessing.StandardScaler()
scaledX = scaler.fit_transform(X)

wcss = []
silhouette = []
for i in range(0,10):
    kmeans = sk.cluster.KMeans(n_clusters=3)
    cluster_labels = kmeans.fit_predict(X)
    silhouette.append(sk.metrics.silhouette_score(X, cluster_labels))
    wcss.append(kmeans.inertia_)


    #cm = sk.metrics.cluster.contingency_matrix(y, cluster_labels)
    
print(silhouette)

# fig = plt.figure()
# colours=["red","green","blue"]
# markers = ['o', 'x', '^']
# for i in range(0, X.shape[0]):
#     plt.scatter(X.iloc[i]["length"], X.iloc[i]["width"], marker = markers[y[i]-1], color = colours[cluster_labels[i]])
# plt.show()
