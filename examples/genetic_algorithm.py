"""遗传算法示例：用 GA 求 5 维 Rastrigin 函数最小值，对比随机搜索。

Rastrigin 函数 f(x)=10n+Σ[x_i²-10cos(2πx_i)] 有大量局部极小，全局最小在原点 (f=0)，
是检验全局优化能力的经典测试函数。维度越高、局部极值越多，越能体现 GA 选择压力的价值。
纯 NumPy 实现：锦标赛选择 + 算术交叉 + 高斯变异 + 精英保留。
"""

import numpy as np
import matplotlib.pyplot as plt


def rastrigin(x):
    """Rastrigin 函数，x 可以是 (n, dim) 数组，返回每个个体的函数值。"""
    x = np.atleast_2d(x)
    dim = x.shape[1]
    return 10 * dim + np.sum(x**2 - 10 * np.cos(2 * np.pi * x), axis=1)


def tournament_select(fit, k=3):
    """锦标赛选择：随机抽 k 个，返回适应度最高的个体索引。"""
    idx = rng.integers(0, len(fit), k)
    return idx[np.argmax(fit[idx])]


def run_ga(size, dim, bound, n_gen, elite=3):
    """运行遗传算法，返回最终种群、最优解、最优值与每代累计最优历史。"""
    pop = rng.uniform(-bound, bound, (size, dim))
    best_so_far = np.inf
    history = []
    for gen in range(n_gen):
        vals = rastrigin(pop)
        fit = -vals  # 求最小值 → 适应度取负
        order = np.argsort(fit)[::-1]

        # 精英保留：最优个体不参与变异，直接送入下一代
        new_pop = [pop[i].copy() for i in order[:elite]]

        # 变异强度随代数衰减：前期全局探索，后期局部收敛
        sigma = bound * 0.35 * (1 - gen / n_gen) + 0.01

        while len(new_pop) < size:
            p1 = pop[tournament_select(fit)]
            p2 = pop[tournament_select(fit)]
            child = 0.5 * p1 + 0.5 * p2          # 算术交叉
            child = child + rng.normal(0, sigma, dim)  # 高斯变异
            new_pop.append(np.clip(child, -bound, bound))

        pop = np.array(new_pop)
        gen_best = rastrigin(pop).min()
        best_so_far = min(best_so_far, gen_best)
        history.append(best_so_far)
    vals = rastrigin(pop)
    best_idx = np.argmin(vals)
    return pop, pop[best_idx], vals[best_idx], np.array(history)


def main():
    global rng
    rng = np.random.default_rng(42)

    # 5 维：局部极值数量随维度指数增长，随机搜索极难碰运气
    size, dim, bound, n_gen = 80, 5, 5.12, 150

    # ---------- 遗传算法 ----------
    pop, best_x, best_val, ga_history = run_ga(size, dim, bound, n_gen)
    print("=== 遗传算法：5 维 Rastrigin 函数最小化 ===")
    print(f"全局最优: f(0,...,0)=0")
    print(f"GA 找到:   x={np.round(best_x, 5)}, f={best_val:.6f}")
    print(f"GA 累计最优: 第1代 {ga_history[0]:.4f} → 第{n_gen}代 {ga_history[-1]:.6f}")

    # ---------- 随机搜索对照（同等评估次数，无选择压力）----------
    total_evals = size * n_gen
    rand_points = rng.uniform(-bound, bound, (total_evals, dim))
    rand_vals = rastrigin(rand_points)
    rand_best = np.minimum.accumulate(rand_vals)
    rand_aligned = rand_best[(np.arange(n_gen) + 1) * size - 1]
    rand_best_x = rand_points[np.argmin(rand_vals)]
    print(f"随机搜索: x={np.round(rand_best_x, 5)}, f={rand_vals.min():.6f}")
    print(f"同等评估次数下，GA 结果是随机搜索的 {rand_vals.min() / max(best_val, 1e-9):.1f} 分之一")

    # ---------- 可视化 ----------
    # 图1：累计最优适应度曲线（两者统一为累计最优口径）
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ga_history, color="#c44e52", lw=2, label="Genetic Algorithm")
    ax.plot(rand_aligned, color="#4c72b0", lw=2, ls="--", label="Random Search")
    ax.set_xlabel("generation")
    ax.set_ylabel("best f(x) so far (log scale)")
    ax.set_title("GA vs Random Search on 5-D Rastrigin Function")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("examples/genetic_algorithm_convergence.png", dpi=120)
    plt.close(fig)

    # 图2：Rastrigin 地形（前两维）+ 种群分布投影（初始 vs 最终）
    xx = np.linspace(-bound, bound, 300)
    yy = np.linspace(-bound, bound, 300)
    X, Y = np.meshgrid(xx, yy)
    # 固定其余维度为 0，只看前两维地形
    grid = np.column_stack([X.ravel(), Y.ravel(), np.zeros((X.size, dim - 2))])
    Z = rastrigin(grid).reshape(X.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax in axes:
        ax.contour(X, Y, Z, levels=20, cmap="gray", alpha=0.5)
        ax.plot(0, 0, "r*", ms=14, label="global optimum")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.set_xlim(-bound, bound)
        ax.set_ylim(-bound, bound)

    init_pop = rng.uniform(-bound, bound, (size, dim))
    axes[0].scatter(init_pop[:, 0], init_pop[:, 1], c="#4c72b0", s=25, alpha=0.7, label="initial population")
    axes[0].set_title("Initial Population (projected on x1-x2)")
    axes[0].legend(fontsize=8)

    axes[1].scatter(pop[:, 0], pop[:, 1], c="#55a868", s=25, alpha=0.7, label="final population")
    axes[1].scatter(best_x[0], best_x[1], c="#c44e52", marker="o", s=60, label="GA best")
    axes[1].set_title(f"Final Population ({n_gen} generations, projected)")
    axes[1].legend(fontsize=8)

    fig.suptitle("Genetic Algorithm: Population Convergence on Rastrigin (5-D)", fontsize=13)
    fig.tight_layout()
    fig.savefig("examples/genetic_algorithm_population.png", dpi=120)
    plt.close(fig)

    print("\n结果图: examples/genetic_algorithm_convergence.png, examples/genetic_algorithm_population.png")


if __name__ == "__main__":
    main()
