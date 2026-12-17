"""龙格现象对比：等距节点 vs 切比雪夫节点的高次拉格朗日插值。

对龙格函数 f(x) = 1/(1 + 25x^2) 在 [-1, 1] 上插值：
- 等距节点：节点数增加时，区间边缘出现剧烈震荡（龙格现象），误差反而变大。
- 切比雪夫节点：节点向两端聚集，能有效抑制震荡，误差随节点数单调下降。

纯 NumPy 手写拉格朗日插值，不依赖 sklearn 编译扩展。
"""

import numpy as np
import matplotlib.pyplot as plt


def runge(x):
    """龙格函数。"""
    return 1.0 / (1.0 + 25.0 * x**2)


def lagrange_interpolate(x_nodes, y_nodes, x_query):
    """拉格朗日插值：对 x_query 中每个点计算插值结果。"""
    result = np.zeros_like(x_query, dtype=float)
    n = len(x_nodes)
    for i in range(n):
        basis = np.ones_like(x_query, dtype=float)
        for j in range(n):
            if i != j:
                basis *= (x_query - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * basis
    return result


def chebyshev_nodes(n):
    """[-1, 1] 上的 n 个切比雪夫节点（第一类零点）。"""
    k = np.arange(1, n + 1)
    return np.cos((2 * k - 1) / (2 * n) * np.pi)


def main():
    # 密集网格（2001 点）作为评估基准
    x_dense = np.linspace(-1, 1, 2001)
    y_true = runge(x_dense)

    # 对比的节点数：5, 9, 13, 17（等距与切比雪夫各一组）
    node_counts = [5, 9, 13, 17]

    equidistant_errors = []
    chebyshev_errors = []

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, n in zip(axes.ravel(), node_counts):
        # 等距节点
        x_eq = np.linspace(-1, 1, n)
        y_eq = lagrange_interpolate(x_eq, runge(x_eq), x_dense)
        eq_max_err = np.max(np.abs(y_eq - y_true))
        equidistant_errors.append(eq_max_err)

        # 切比雪夫节点
        x_cheb = chebyshev_nodes(n)
        y_cheb = lagrange_interpolate(x_cheb, runge(x_cheb), x_dense)
        cheb_max_err = np.max(np.abs(y_cheb - y_true))
        chebyshev_errors.append(cheb_max_err)

        # 画图
        ax.plot(x_dense, y_true, "k--", lw=1.5, label="true")
        ax.plot(x_dense, y_eq, label=f"equidistant (max err {eq_max_err:.3f})")
        ax.plot(x_dense, y_cheb, label=f"Chebyshev (max err {cheb_max_err:.3f})")
        ax.scatter(x_eq, runge(x_eq), marker="o", s=25, zorder=5, alpha=0.7)
        ax.scatter(x_cheb, runge(x_cheb), marker="x", s=35, zorder=5)
        ax.set_title(f"n = {n} nodes")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_ylim(-0.5, 1.5)
        ax.legend(fontsize=8)

        print(f"n={n:2d}  等距最大误差={eq_max_err:.6f}  切比雪夫最大误差={cheb_max_err:.6f}")

    plt.tight_layout()
    plt.savefig("examples/runge_comparison.png", dpi=120)
    print("图像已保存：examples/runge_comparison.png")

    # 误差随节点数变化曲线
    plt.figure(figsize=(8, 5))
    plt.plot(node_counts, equidistant_errors, "o-", label="equidistant")
    plt.plot(node_counts, chebyshev_errors, "s-", label="Chebyshev")
    plt.xlabel("number of nodes")
    plt.ylabel("max absolute error")
    plt.title("Runge phenomenon: error vs node count")
    plt.legend()
    plt.tight_layout()
    plt.savefig("examples/runge_error_curve.png", dpi=120)
    print("图像已保存：examples/runge_error_curve.png")

    print("\n结论：等距节点下误差随节点数增加反而上升（龙格现象）；")
    print("      切比雪夫节点下误差单调下降，有效抑制边缘震荡。")


if __name__ == "__main__":
    main()
