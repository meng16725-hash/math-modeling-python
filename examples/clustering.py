"""聚类示例：纯 NumPy 手写 K-means 对二维点集分簇。

不依赖 sklearn 的编译扩展，便于在受限环境运行，也贴合数学建模"手写算法"的学习目的。
"""

import numpy as np
import matplotlib.pyplot as plt


def make_blobs(n_per_cluster=100, centers=None, cluster_std=0.7, seed=42):
    """生成若干高斯簇，返回数据点与真实标签。"""
    if centers is None:
        centers = np.array([[2.0, 2.0], [-2.0, -2.0], [2.0, -2.0]])
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for idx, center in enumerate(centers):
        cloud = rng.normal(loc=center, scale=cluster_std, size=(n_per_cluster, 2))
        points.append(cloud)
        labels.append(np.full(n_per_cluster, idx))
    return np.vstack(points), np.concatenate(labels)


def kmeans(X, k, max_iter=100, seed=0):
    """手写 K-means：返回簇标签、簇中心与迭代次数。"""
    rng = np.random.default_rng(seed)
    # 随机选 k 个点作为初始中心
    centers = X[rng.choice(len(X), size=k, replace=False)].copy()

    for it in range(1, max_iter + 1):
        # E 步：每个点归到最近的中心
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(distances, axis=1)

        # M 步：重新计算中心
        new_centers = centers.copy()
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                new_centers[j] = members.mean(axis=0)

        if np.allclose(new_centers, centers):
            return labels, new_centers, it
        centers = new_centers

    return labels, centers, max_iter


def silhouette_score(X, labels):
    """轮廓系数（简化版）：越接近 1 聚类效果越好。"""
    scores = []
    for i in range(len(X)):
        same = X[labels == labels[i]]
        if len(same) <= 1:
            continue
        a = np.mean(np.linalg.norm(same - X[i], axis=1))
        other_clusters = [np.mean(np.linalg.norm(X[labels == c] - X[i], axis=1))
                          for c in np.unique(labels) if c != labels[i]]
        if not other_clusters:
            continue
        b = min(other_clusters)
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def main():
    X, y_true = make_blobs()
    labels, centers, n_iter = kmeans(X, k=3, seed=0)

    print(f"样本数：{len(X)}")
    print(f"迭代次数：{n_iter}")
    print(f"簇中心：\n{np.round(centers, 3)}")
    print(f"轮廓系数（越接近 1 越好）：{silhouette_score(X, labels):.4f}")

    # 绘图：左为真实标签，右为聚类结果
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(X[:, 0], X[:, 1], c=y_true, cmap="viridis", s=15)
    axes[0].set_title("True labels")
    axes[1].scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=15)
    axes[1].scatter(centers[:, 0], centers[:, 1],
                    marker="x", c="red", s=120, linewidths=3, label="centroids")
    axes[1].set_title("K-means result (NumPy)")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
    plt.tight_layout()
    plt.savefig("examples/clustering_result.png", dpi=120)
    print("图像已保存：examples/clustering_result.png")


if __name__ == "__main__":
    main()
