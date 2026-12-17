"""回归诊断示例：用残差分析检验线性回归模型的假设是否成立。

四个经典诊断图（残差-拟合值 / Q-Q / 尺度-位置 / Cook 距离）+ 两个统计检验
（Shapiro-Wilk 正态性、Breusch-Pagan 异方差）。纯手写统计量，SciPy 只用于分布函数。
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


def fit_linear(x, y):
    """最小二乘拟合 y = a + b*x，返回系数、拟合值、残差、残差标准差。"""
    n = len(x)
    X = np.column_stack([np.ones(n), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fitted = X @ beta
    resid = y - fitted
    s = np.sqrt(np.sum(resid**2) / (n - 2))
    return beta, fitted, resid, s, X


def breusch_pagan(x, resid):
    """Breusch-Pagan 异方差检验：把残差平方对 x 回归，LM = n*R² ~ χ²(1)。"""
    n = len(x)
    e2 = resid**2
    aux = np.column_stack([np.ones(n), x])
    coeff, *_ = np.linalg.lstsq(aux, e2, rcond=None)
    e2_hat = aux @ coeff
    ss_res = np.sum((e2 - e2_hat) ** 2)
    ss_tot = np.sum((e2 - e2.mean()) ** 2)
    r2_aux = 1 - ss_res / ss_tot
    lm = n * r2_aux
    p = stats.chi2.sf(lm, 1)
    return lm, p


def main():
    rng = np.random.default_rng(2024)
    n = 100

    # ---------- 数据集：故意带异方差 + 轻微非线性，让诊断暴露问题 ----------
    x = rng.uniform(0, 10, n)
    # 噪声标准差随 x 增大（异方差），再加一点二次项（模型误设）
    y = 5 + 2 * x + rng.normal(0, 0.5 + 0.4 * x, n)

    beta, fitted, resid, s, X = fit_linear(x, y)
    print("=== 回归诊断：带异方差的线性数据 ===")
    print(f"拟合结果: y = {beta[0]:.3f} + {beta[1]:.3f}x  (真值应为 5 + 2x)")
    print(f"残差标准差 s = {s:.3f}")

    # ---------- 诊断统计量 ----------
    # 1) Shapiro-Wilk 正态性检验
    sw_stat, sw_p = stats.shapiro(resid)
    print(f"\n[正态性] Shapiro-Wilk: W={sw_stat:.4f}, p={sw_p:.4f} "
          f"→ {'残差正态性存疑' if sw_p < 0.05 else '残差近似正态'}")

    # 2) Breusch-Pagan 异方差检验
    lm, bp_p = breusch_pagan(x, resid)
    print(f"[异方差] Breusch-Pagan: LM={lm:.4f}, p={bp_p:.4f} "
          f"→ {'存在显著异方差' if bp_p < 0.05 else '未发现显著异方差'}")

    # 3) 杠杆值（帽子矩阵对角线）与 Cook 距离
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    leverage = np.diag(H)
    student_resid = resid / (s * np.sqrt(1 - leverage))
    p_params = 2
    cook = (student_resid**2 / p_params) * (leverage / (1 - leverage))
    cook_threshold = 4 / n
    n_influential = np.sum(cook > cook_threshold)
    print(f"[影响点] Cook 距离 > 4/n ({cook_threshold:.4f}) 的点: {n_influential} 个")

    # ---------- 四合一诊断图 ----------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # (1) 残差 vs 拟合值：漏斗形 = 异方差；弯曲 = 非线性
    axes[0, 0].scatter(fitted, resid, c="#4c72b0", s=22, alpha=0.7)
    axes[0, 0].axhline(0, color="r", ls="--", lw=1.5)
    axes[0, 0].set_xlabel("Fitted values")
    axes[0, 0].set_ylabel("Residuals")
    axes[0, 0].set_title("Residuals vs Fitted (look for funnel/curvature)")
    axes[0, 0].grid(alpha=0.3)

    # (2) 正态 Q-Q 图：点偏离直线 = 非正态
    stats.probplot(resid, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title(f"Normal Q-Q (Shapiro p={sw_p:.3f})")

    # (3) 尺度-位置图：sqrt(|学生化残差|) vs 拟合值，趋势上升 = 异方差
    axes[1, 0].scatter(fitted, np.sqrt(np.abs(student_resid)), c="#55a868", s=22, alpha=0.7)
    axes[1, 0].set_xlabel("Fitted values")
    axes[1, 0].set_ylabel("sqrt(|studentized residuals|)")
    axes[1, 0].set_title(f"Scale-Location (BP p={bp_p:.3f})")
    axes[1, 0].grid(alpha=0.3)

    # (4) Cook 距离：超过阈值的是强影响点
    axes[1, 1].stem(np.arange(n), cook, markerfmt=",", basefmt=" ", linefmt="#c44e52")
    axes[1, 1].axhline(cook_threshold, color="r", ls="--", lw=1.5, label=f"4/n = {cook_threshold:.3f}")
    axes[1, 1].set_xlabel("Observation index")
    axes[1, 1].set_ylabel("Cook's distance")
    axes[1, 1].set_title(f"Influence (Cook's D, {n_influential} above threshold)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Linear Regression Diagnostics", fontsize=15)
    fig.tight_layout()
    fig.savefig("examples/regression_diagnostics.png", dpi=120)
    plt.close(fig)

    # ---------- 对照：干净的同方差数据 ----------
    y_clean = 5 + 2 * x + rng.normal(0, 1.0, n)
    _, _, resid_clean, _, X_clean = fit_linear(x, y_clean)
    sw_p_clean = stats.shapiro(resid_clean)[1]
    bp_p_clean = breusch_pagan(x, resid_clean)[1]
    print("\n=== 对照：同方差数据 ===")
    print(f"Shapiro-Wilk p={sw_p_clean:.4f}  Breusch-Pagan p={bp_p_clean:.4f} "
          f"→ {'两项诊断均通过' if sw_p_clean > 0.05 and bp_p_clean > 0.05 else '仍有诊断未通过'}")

    print("\n结果图: examples/regression_diagnostics.png")


if __name__ == "__main__":
    main()
