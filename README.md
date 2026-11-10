# K-Means Clustering and PCA Analysis

A self-directed project for CPS 803 (Machine Learning) at Toronto Metropolitan University, exploring how preprocessing choices affect K-Means clustering on the UCI Seeds dataset.

## Dataset

The [UCI Seeds dataset](https://archive.ics.uci.edu/dataset/236/seeds) contains 210 wheat kernels from three varieties (Kama, Rosa, Canadian), each described by 7 continuous measurements: area, perimeter, compactness, length, width, asymmetry, and groove length. The variety label was withheld from the algorithm and used only for evaluation.

## Method

- Standardized features with scikit-learn's `StandardScaler`
- Reduced dimensionality with `PCA`, comparing 2 components against the full feature set (and 3 to 6 components)
- Ran K-Means with k = 3 for 10 runs per configuration with random centroid initialization
- Also tested unstandardized data and subsets of features with high-variance attributes removed

## Evaluation

Three metrics were tried in turn:

1. **Cluster entropy** against the true labels. The two pipelines scored nearly identically (weighted entropy of 0.431 with PCA vs 0.429 without).
2. **SSE (inertia).** PCA appeared to cut SSE by more than 50%, but this turned out to be an artifact: removing dimensions removes terms from the Euclidean distance, so SSE falls mechanically and cannot fairly compare feature spaces of different sizes.
3. **Silhouette score**, which measures relative rather than absolute distances. Both pipelines' cluster assignments were scored on the same feature space so the comparison is like for like.

## Results

| Pipeline | Average silhouette score (10 runs) |
|---|---|
| Standardization only | 0.470 |
| Standardization + 2-component PCA | 0.553 |

- Standardization was the most reliable improvement to cluster separation.
- 2-component PCA improved the average silhouette score by about 18%, consistently across runs.
- Every tested combination of dropped features reduced cluster quality.

Further validation with other metrics such as the Calinski-Harabasz or Davies-Bouldin index would strengthen these conclusions.

## Files

| File | Description |
|---|---|
| `report.pdf` | Full write-up |
| `seedDataClustering.py` | Standardization + PCA pipeline compared against the non-PCA pipeline |
| `seedDataClusteringNoPCA.py` | Non-PCA baseline |
| `seeds_dataset.txt` | Dataset |
| `attribute_labels.txt` | Feature names |
| `*entropies.txt` | Saved contingency matrices from earlier runs |

## Running

```bash
pip install numpy pandas scikit-learn matplotlib
python seedDataClustering.py
```
