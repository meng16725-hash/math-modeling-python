"""假设检验示例：单样本 t / 双样本 t / 卡方拟合优度 / 正态性检验。

每个检验都手写统计量，再与 SciPy 内置函数交叉验证结果一致性。
SciPy 仅用于分布的分位数与 p 值计算（t / chi2 / shapiro）。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def one_sample_t(x, mu0):
    """单样本 t 检验：H0 均值=mu0。手写 t 统计量，p 值用 t 分布。"""
    n = len(x)
    t = (x.mean() - mu0) / (x.std(ddof=1) / np.sqrt(n))
    p = 2 * stats.t.sf(abs(t), n - 1)  # 双尾
    return t, p


def two_sample_t(a, b):
    """Welch 双样本 t 检验：H0 两总体均值相等（不假设方差齐）。"""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    t = (a.mean() - b.mean()) / np.sqrt(va / na + vb / nb)
    # Welch-Satterthwaite 自由度
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return t, p, df


def chi2_gof(observed, expected):
    """卡方拟合优度检验：手写 Pearson χ² 统计量。"""
    chi2 = np.sum((observed - expected) ** 2 / expected)
    df = len(observed) - 1
    p = stats.chi2.sf(chi2, df)
    return chi2, p, df


def main():
    rng = np.random.default_rng(7)
    alpha = 0.05

    # ---------- 1. 单样本 t 检验 ----------
    # H0: 某零件平均长度 = 10cm；抽样 50 个，真实均值 10.6（应拒绝 H0）
    sample = rng.normal(10.6, 0.8, 50)
    t, p = one_sample_t(sample, 10.0)
    t_sp, p_sp = stats.ttest_1samp(sample, 10.0)
    print("=== 1. 单样本 t 检验 (H0: μ=10) ===")
    print(f"手写: t={t:.4f}, p={p:.6f}  |  SciPy: t={t_sp:.4f}, p={p_sp:.6f}")
    print(f"结论: {'拒绝 H0（均值显著不为 10）' if p < alpha else '不拒绝 H0'}")

    # ---------- 2. 双样本 t 检验 ----------
    # 比较两种工艺的产品强度，工艺 B 均值更高
    group_a = rng.normal(50, 5, 40)
    group_b = rng.normal(55, 6, 35)
    t2, p2, df = two_sample_t(group_a, group_b)
    t2_sp, p2_sp = stats.ttest_ind(group_a, group_b, equal_var=False)
    print("\n=== 2. 双样本 t 检验 (H0: 两工艺均值相等) ===")
    print(f"手写: t={t2:.4f}, p={p2:.6f}, df={df:.2f}  |  SciPy: t={t2_sp:.4f}, p={p2_sp:.6f}")
    print(f"结论: {'拒绝 H0（两工艺均值有显著差异）' if p2 < alpha else '不拒绝 H0'}")

    # ---------- 3. 卡方拟合优度检验 ----------
    # 掷骰子 120 次，检验是否公平
    observed = np.bincount(rng.integers(1, 7, 120), minlength=7)[1:]
    expected = np.full(6, 120 / 6)
    chi2, p3, df3 = chi2_gof(observed, expected)
    chi2_sp, p3_sp = stats.chisquare(observed, expected)
    print("\n=== 3. 卡方拟合优度检验 (H0: 骰子公平) ===")
    print(f"观测频数: {observed}, 期望: {expected.astype(int)}")
    print(f"手写: χ²={chi2:.4f}, p={p3:.6f}  |  SciPy: χ²={chi2_sp:.4f}, p={p3_sp:.6f}")
    print(f"结论: {'拒绝 H0（骰子可能不公平）' if p3 < alpha else '不拒绝 H0（骰子公平）'}")

    # ---------- 4. 正态性检验 ----------
    normal_data = rng.normal(0, 1, 100)
    skewed_data = rng.exponential(1.0, 100)
    w1, pw1 = stats.shapiro(normal_data)
    w2, pw2 = stats.shapiro(skewed_data)
    print("\n=== 4. Shapiro-Wilk 正态性检验 (H0: 数据来自正态总体) ===")
    print(f"正态数据: W={w1:.4f}, p={pw1:.4f} → {'拒绝' if pw1 < alpha else '不拒绝'}")
    print(f"指数数据: W={w2:.4f}, p={pw2:.4f} → {'拒绝' if pw2 < alpha else '不拒绝'}")

    # ---------- 可视化 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (1) 单样本 t：样本分布 + 假设均值线
    axes[0, 0].hist(sample, bins=12, color="#4c72b0", alpha=0.75, edgecolor="white")
    axes[0, 0].axvline(10.0, color="r", ls="--", lw=2, label="H0: μ=10")
    axes[0, 0].axvline(sample.mean(), color="g", lw=2, label=f"sample mean={sample.mean():.2f}")
    axes[0, 0].set_title(f"One-sample t-test (p={p:.4f})")
    axes[0, 0].legend(fontsize=8)

    # (2) 双样本 t：两组箱线图
    axes[0, 1].boxplot([group_a, group_b], tick_labels=["Process A", "Process B"])
    axes[0, 1].set_title(f"Two-sample t-test (p={p2:.4f})")
    axes[0, 1].set_ylabel("strength")

    # (3) 卡方：观测 vs 期望频数
    pos = np.arange(6)
    axes[1, 0].bar(pos - 0.2, observed, 0.4, color="#4c72b0", label="observed")
    axes[1, 0].bar(pos + 0.2, expected, 0.4, color="#c44e52", alpha=0.7, label="expected")
    axes[1, 0].set_xticks(pos)
    axes[1, 0].set_xticklabels([str(i) for i in range(1, 7)])
    axes[1, 0].set_xlabel("dice face")
    axes[1, 0].set_ylabel("frequency")
    axes[1, 0].set_title(f"Chi-square GOF (p={p3:.4f})")
    axes[1, 0].legend(fontsize=8)

    # (4) 正态性：两组数据的 Q-Q 对比
    stats.probplot(normal_data, dist="norm", plot=axes[1, 1])
    axes[1, 1].get_lines()[0].set_color("#55a868")
    axes[1, 1].get_lines()[0].set_markerfacecolor("#55a868")
    axes[1, 1].get_lines()[1].set_color("#55a868")
    stats.probplot(skewed_data, dist="norm", plot=axes[1, 1])
    axes[1, 1].get_lines()[2].set_color("#c44e52")
    axes[1, 1].get_lines()[2].set_markerfacecolor("#c44e52")
    axes[1, 1].get_lines()[3].set_color("#c44e52")
    axes[1, 1].set_title(f"Normality: normal p={pw1:.3f}, exponential p={pw2:.2e}")
    axes[1, 1].legend_ = None

    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.suptitle("Hypothesis Testing Examples", fontsize=15)
    fig.tight_layout()
    fig.savefig("examples/hypothesis_testing.png", dpi=120)
    plt.close(fig)

    print("\n结果图: examples/hypothesis_testing.png")


if __name__ == "__main__":
    main()
