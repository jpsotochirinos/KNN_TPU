# KD-Tree & KNN on Cloud TPU (NumPy / JAX)

M.Sc. in Computer Science project implementing and benchmarking **KD-Tree** and **K-Nearest Neighbors (KNN)** in **NumPy** and **JAX** on a Google Cloud **TPU VM**, evaluated using the MovieLens dataset (`movie_rating.csv`).

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `KNN/` | Baseline KD-Tree (`kdtree.py`) and KNN (`knn.py`) implementations in Python/NumPy. |
| `kdtree/` | KD-Tree implementations (`kdtree.py`, `kdtreejax.py`), dataset loader (`readata.py`), and precomputed neighbor utilities (`loadknn.py`). |
| `kdtree_jax/` | JAX-accelerated KD-Tree & KNN script (`kdtreejax.py`), MovieLens ratings (`movie_rating.csv`), and benchmark result plots (`01.png`–`06.png`). |

## Highlights

- Compares pure **NumPy** execution against **JAX** (`jax.numpy`, `jit`, `vmap`, `device_put`) for spatial partitioning and nearest-neighbor queries.
- Evaluated on multi-dimensional user/movie rating vectors from MovieLens.
- Benchmark plots are available under `kdtree_jax/01.png` through `kdtree_jax/06.png`.

## Related

- Standalone JAX KD-Tree repository: [`kdtree_jax`](https://github.com/jpsotochirinos/kdtree_jax)
- Author: [Jean Soto](https://jeansoto.me)
