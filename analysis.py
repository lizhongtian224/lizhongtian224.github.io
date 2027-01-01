"""Core analysis for the MERFISH course project.

Usage: python analysis.py reference.h5ad cortex.h5ad
Reference: normalized Zhang et al. expression with obs.sample_id and obs.subclass.
Query: raw counts for the manually selected cortex after quality filtering.
The experimental inputs and individual predictions are not distributed.
Requires scanpy, igraph, leidenalg, scikit-learn, pandas, numpy.
"""
import sys
import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, scale


def fit(x, y):
    return MLPClassifier(max_iter=500, random_state=42).fit(x, y)


def predict(model, data, genes):
    """Build the graph within the target batch, without its labels."""
    sc.tl.pca(data, n_comps=30 if data.n_vars == 93 else 50, svd_solver="arpack", random_state=0)
    sc.pp.neighbors(data, n_neighbors=10, n_pcs=30, random_state=0)
    sc.tl.leiden(data, resolution=0.5, random_state=0)
    graph = data.obsp["connectivities"].tocsr()
    clusters = data.obs.leiden.to_numpy(dtype=str)
    groups = clusters.astype(object)
    prob = model.predict_proba(data[:, genes].X)
    top = prob.argmax(axis=1)

    # Split heterogeneous clusters once before pooling probabilities.
    for c in np.unique(clusters):
        ix = np.flatnonzero(clusters == c)
        if np.bincount(top[ix]).max() >= 0.6 * len(ix):
            continue
        edges = graph[ix][:, ix].tocoo()
        g = ig.Graph(len(ix), list(zip(edges.row, edges.col)), directed=True)
        sub = la.find_partition(
            g, la.RBConfigurationVertexPartition, weights=edges.data.tolist(),
            resolution_parameter=0.1, seed=42, n_iterations=-1)
        groups[ix] = [f"{c}_{i}" for i in sub.membership]

    # Exclude the cell itself from its cluster mean.
    table = pd.DataFrame(prob).groupby(groups)
    others = table.transform("sum").to_numpy() - prob
    size = table[0].transform("size").to_numpy()
    others /= np.maximum(size - 1, 1)[:, None]
    confidence = prob.max(axis=1)
    weight = np.select([confidence >= .9, confidence >= .7, confidence >= .5],
                       [1., .8, .5], default=.2)[:, None]
    fused = weight * prob + (1 - weight) * others
    return np.where(fused.max(axis=1) >= .6,
                    model.classes_[fused.argmax(axis=1)], "Uncertain")


def main(reference, cortex):
    ref = sc.read_h5ad(reference)
    query = sc.read_h5ad(cortex)
    genes = query.var_names.intersection(ref.var_names, sort=False)
    assert len(genes) == 93
    x = ref[:, genes].X
    x = (x.toarray() if hasattr(x, "toarray") else x).astype("float32")
    mouse = ref.obs.sample_id.str.split("_").str[0].to_numpy()
    train, test = mouse == "mouse2", mouse == "mouse1"
    y = ref.obs.subclass.to_numpy()
    model = fit(StandardScaler().fit_transform(x[train]), y[train])
    # Separate, unsupervised scaling of the entire held-out batch.
    target = sc.AnnData(StandardScaler().fit_transform(x[test]))
    target.var_names = genes
    pred = predict(model, target, genes)
    print("Accuracy", np.mean(pred == y[test]))
    print("Coverage", np.mean(pred != "Uncertain"))
    print("Macro F1", f1_score(y[test], pred, labels=model.classes_, average="macro"))

    # Only after evaluation, refit using both mice.
    model = fit(scale(x), y)
    sc.pp.normalize_total(query, target_sum=200)
    sc.pp.log1p(query)
    sc.pp.scale(query, max_value=10)
    labels = predict(model, query, genes)
    sc.tl.umap(query, random_state=0)
    print(pd.Series(labels).value_counts())


if __name__ == "__main__":
    main(*sys.argv[1:])
