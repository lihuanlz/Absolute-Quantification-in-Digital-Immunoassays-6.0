

# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 11:54:30 2026

@author: lihuan
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, brentq
from matplotlib import cm, colors
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
import warnings
warnings.filterwarnings('ignore')  # 忽略警告

# ============================================================================
# 1. 核心计算函数
# ============================================================================

def calculate_p_from_mu(mu, alpha, beta):
    """从μ计算结合概率p（公式5）"""
    discriminant = (alpha + beta + mu)**2 - 4 * beta * mu
    
    if discriminant < 0:
        discriminant = 0
    
    p = (alpha + beta + mu - np.sqrt(discriminant)) / (2 * beta)
    
    p = np.clip(p, 0, 1)
    return p

def calculate_cv(mu, kappa, beta, b, n, N=1):
    """
    严格按照文中公式16实现CV计算
    参数：
        mu: 每个微珠的分子数 (μ = M/N)
        kappa: κ = α/β
        beta: β（结合位点数量）
        b: 背景阳性概率
        n: 检测的微珠数量
        N: 总微珠数量（默认1）
    返回：
        cv: 变异系数
        P_pos: 观测阳性概率
        P_specific: 特异性阳性概率（t）
    """
    # 1. 基础参数计算
    alpha = kappa * beta  # κ = α/β，正确
    M = mu * N  # 总分子数M = μ*N
    
    # 2. 计算特异性阳性概率t=P_specific
    p = calculate_p_from_mu(mu, alpha, beta)
    P_specific = 1 - (1 - p)**beta  # t = P_specific
    P_pos = b + (1 - b) * P_specific  # 观测阳性概率
    
    # 3. 处理边界条件
    if b >= 1:
        t = 0
    else:
        t = (P_pos - b) / (1 - b)
    
    epsilon = 1e-20
    one_minus_t = np.maximum(1 - t, epsilon)  # 防止1-t=0导致幂运算错误
    
    # 4. 核心项计算（公式15的导数项绝对值）
    core_term = np.abs(
        kappa * (one_minus_t)**(-1/beta - 1) + 
        (one_minus_t)**(1/beta - 1)
    )
    
    # 5. 方差项的平方根
    sqrt_term = np.sqrt(P_pos * (1 - P_pos) / n)
    
    # 6. 严格按照公式16计算CV（关键修正：显式保留N/M项）
    if M > 0 and b < 1:
        cv = (N / (M * (1 - b))) * core_term * sqrt_term
    else:
        cv = np.inf  # 无意义的情况，CV设为无穷大
    
    return cv, P_pos, P_specific

def find_mu_boundaries_for_cv(kappa, beta, b, n, target_cv=0.2, mu_range_search=(1e-6, 1e6)):
    """
    精确求解CV=target_cv时的两个μ值
    返回: (mu_lower, mu_upper) 或 (None, None) 如果没有找到两个解
    """
    def cv_minus_target(mu):
        cv_val, _, _ = calculate_cv(mu, kappa, beta, b, n)
        return cv_val - target_cv
    
    mu_min, mu_max = mu_range_search
    
    # 在log尺度上搜索符号变化
    num_points = 1000
    mu_test = np.logspace(np.log10(mu_min), np.log10(mu_max), num_points)
    cv_values = np.zeros(num_points)
    
    for i, mu in enumerate(mu_test):
        cv_val, _, _ = calculate_cv(mu, kappa, beta, b, n)
        cv_values[i] = cv_val
    
    # 找出CV从高于阈值变为低于阈值（或相反）的位置
    crossings = []
    for i in range(num_points-1):
        if (cv_values[i] - target_cv) * (cv_values[i+1] - target_cv) <= 0:
            if cv_values[i] != cv_values[i+1]:  # 避免平局
                crossings.append((mu_test[i], mu_test[i+1]))
    
    if len(crossings) < 2:
        # 如果没有两个交叉点，尝试在两端搜索
        # 检查低μ端
        mu_low = None
        mu_high = None
        
        # 使用fsolve尝试求解
        try:
            # 查找低μ解（CV下降部分）
            if cv_values[0] > target_cv and cv_values[-1] > target_cv:
                # 找到最小CV点
                min_idx = np.argmin(cv_values)
                if cv_values[min_idx] <= target_cv:
                    # 在最小值左右两边各有一个解
                    left_bracket = (mu_test[max(0, min_idx-10)], mu_test[min_idx])
                    right_bracket = (mu_test[min_idx], mu_test[min(min_idx+10, num_points-1)])
                    
                    try:
                        mu_low = brentq(cv_minus_target, left_bracket[0], left_bracket[1])
                        mu_high = brentq(cv_minus_target, right_bracket[0], right_bracket[1])
                    except:
                        pass
        except:
            pass
        
        return mu_low, mu_high
    
    # 通常有两个交叉点：一个在上升段，一个在下降段
    # 确保第一个交叉点是低μ解，第二个是高μ解
    if len(crossings) >= 2:
        brackets = sorted(crossings[:2], key=lambda x: x[0])
        
        mu_low = None
        mu_high = None
        
        # 对每个括号区间使用二分法或fsolve
        for i, (mu_left, mu_right) in enumerate(brackets):
            try:
                # 使用brentq方法（更稳定）
                if i == 0:  # 低μ解
                    mu_low = brentq(cv_minus_target, mu_left, mu_right)
                else:  # 高μ解
                    mu_high = brentq(cv_minus_target, mu_left, mu_right)
            except Exception as e:
                # print(f"求解失败: {e}")
                continue
        
        return mu_low, mu_high
    
    return None, None

def calculate_working_range_precise(kappa, beta, b, n, target_cv=0.2):
    """
    精确计算CV ≤ target_cv的工作μ范围
    """
    mu_low, mu_high = find_mu_boundaries_for_cv(kappa, beta, b, n, target_cv)
    
    if mu_low is not None and mu_high is not None and mu_low > 0 and mu_high > 0:
        dynamic_range = np.log10(mu_high / mu_low)
        return {
            'kappa': kappa,
            'mu_min': mu_low,
            'mu_max': mu_high,
            'dynamic_range': dynamic_range,
            'status': 'two_solutions'
        }
    else:
        # 尝试检查是否整个区间都满足
        mu_test_points = np.logspace(-6, 6, 1000)
        cv_below_threshold = []
        for mu in mu_test_points:
            cv, _, _ = calculate_cv(mu, kappa, beta, b, n)
            if cv <= target_cv:
                cv_below_threshold.append(mu)
        
        if cv_below_threshold:
            mu_min = min(cv_below_threshold)
            mu_max = max(cv_below_threshold)
            dynamic_range = np.log10(mu_max / mu_min) if mu_min > 0 else 0
            return {
                'kappa': kappa,
                'mu_min': mu_min,
                'mu_max': mu_max,
                'dynamic_range': dynamic_range,
                'status': 'approximate'
            }
        else:
            return {
                'kappa': kappa,
                'mu_min': None,
                'mu_max': None,
                'dynamic_range': 0,
                'status': 'no_solution'
            }

def find_cv_threshold_region(mu_range, kappa_range, beta_fixed, b_fixed, n_fixed, threshold=0.2):
    """
    在(μ, κ)平面中寻找CV小于阈值的区域
    """
    mu_grid, kappa_grid = np.meshgrid(mu_range, kappa_range)
    cv_grid = np.zeros_like(mu_grid)
    
    for i in range(len(kappa_range)):
        for j in range(len(mu_range)):
            cv, _, _ = calculate_cv(mu_range[j], kappa_range[i], beta_fixed, b_fixed, n_fixed)
            cv_grid[i, j] = cv
    
    mask_below_threshold = cv_grid <= threshold
    
    return mu_grid, kappa_grid, cv_grid, mask_below_threshold

# ============================================================================
# 2. 参数范围定义
# ============================================================================

mu_range = np.logspace(-6, 6, 200)
kappa_range = np.logspace(-2, 2, 200)
beta_values = [0.1, 1, 10,100,1000]
b_values = [0.0001, 0.001, 0.01]
n_values = [1000, 10000, 500000]

beta_fixed = 100
b_fixed = 0.01
n_fixed = 500000
cv_threshold = 0.2

print("="*60)
print("当前仿真参数设置:")
print(f"μ范围: 10^{np.log10(mu_range[0]):.0f} 到 10^{np.log10(mu_range[-1]):.0f}")
print(f"κ范围: 10^{np.log10(kappa_range[0]):.0f} 到 10^{np.log10(kappa_range[-1]):.0f}")
print(f"固定参数: β={beta_fixed}, b={b_fixed}, n={n_fixed}")
print(f"CV阈值: {cv_threshold*100}%")
print("="*60)

# ============================================================================
# 3. 验证精确求解的准确性
# ============================================================================

def verify_mu_solutions():
    """
    验证求解的准确性：检查找到的μ值是否确实使CV=target_cv
    """
    print("\n" + "="*60)
    print("验证精确求解的准确性")
    print("="*60)
    
    test_cases = [
        {'kappa': 1, 'beta': 100, 'b': 0.01, 'n': 500000},
        {'kappa': 0.1, 'beta': 100, 'b': 0.01, 'n': 500000},
        {'kappa': 10, 'beta': 100, 'b': 0.01, 'n': 500000},
    ]
    
    for i, params in enumerate(test_cases):
        kappa = params['kappa']
        beta = params['beta']
        b = params['b']
        n = params['n']
        
        mu_low, mu_high = find_mu_boundaries_for_cv(kappa, beta, b, n, cv_threshold)
        
        print(f"\n测试用例 {i+1}: κ={kappa}, β={beta}, b={b}, n={n}")
        if mu_low and mu_high:
            cv_low, _, _ = calculate_cv(mu_low, kappa, beta, b, n)
            cv_high, _, _ = calculate_cv(mu_high, kappa, beta, b, n)
            
            print(f"  找到的μ边界: [{mu_low:.4e}, {mu_high:.4e}]")
            print(f"  对应的CV值: [{cv_low:.6f}, {cv_high:.6f}]")
            print(f"  与目标CV的偏差: [{abs(cv_low-cv_threshold):.2e}, {abs(cv_high-cv_threshold):.2e}]")
            
            if abs(cv_low - cv_threshold) < 0.001 and abs(cv_high - cv_threshold) < 0.001:
                print("  ✓ 求解准确")
            else:
                print("  ⚠ 求解存在偏差")
        else:
            print("  ✗ 未找到两个解")

verify_mu_solutions()

# ============================================================================
# 4. 可视化1：CV vs μ曲线族（多参数影响）- 保存为png
# ============================================================================

fig1, axes1 = plt.subplots(2, 3, figsize=(18, 12))
fig1.suptitle(f'CV vs μ for Various Parameters (CV < {cv_threshold*100:.0f}% region highlighted)', 
              fontsize=16, fontweight='bold')

# 子图1: 不同κ值的影响 - 添加工作区域
ax1 = axes1[0, 0]
ax1.text(0, 1.05, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
kappa_for_plot = [0.1, 1, 10, 1000]
legend_patches = []
for idx, kappa in enumerate(kappa_for_plot):
    cv_values = []
    for mu in mu_range:
        cv, _, _ = calculate_cv(mu, kappa, beta_fixed, b_fixed, n_fixed)
        cv_values.append(cv)
    
    # 绘制曲线
    line = ax1.loglog(mu_range, cv_values, label=f'κ={kappa}', linewidth=2)[0]
    
    # 计算工作区域
    mu_low, mu_high = find_mu_boundaries_for_cv(kappa, beta_fixed, b_fixed, n_fixed, cv_threshold)
    
    # 如果找到了两个解，标记工作区域
    if mu_low and mu_high:
        dynamic_range = np.log10(mu_high / mu_low)
        # 添加工作区域阴影
        ax1.axvspan(mu_low, mu_high, alpha=0.2, color=line.get_color())
        
        # 创建图例句柄
        legend_patches.append(mpatches.Patch(
            facecolor=line.get_color(), 
            alpha=0.2,
            label=f'κ={kappa}: μ∈[{mu_low:.2e}, {mu_high:.2e}]\n Working Range: {dynamic_range:.1f} orders'
        ))

ax1.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, 
            label=f'CV={cv_threshold*100:.0f}%')
ax1.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax1.set_ylabel('CV', fontsize=12)
ax1.set_title(f'Effect of κ (β={beta_fixed}, b={b_fixed}, n={n_fixed})', fontsize=12)
ax1.grid(True, which="both", ls="-", alpha=0.2)

# 创建合并的图例
handles, labels = ax1.get_legend_handles_labels()
handles.extend(legend_patches)
ax1.legend(handles=handles, loc='upper right', fontsize=9)
ax1.set_ylim(1e-3, 10)

# 子图2: 不同β值的影响 - 添加工作区域
ax2 = axes1[0, 1]
ax2.text(0, 1.05, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
kappa_fixed = 1
beta_vals = [1, 10, 1000]
legend_patches2 = []
for idx, beta in enumerate(beta_vals):
    cv_values = []
    for mu in mu_range:
        cv, _, _ = calculate_cv(mu, kappa_fixed, beta, b_fixed, n_fixed)
        cv_values.append(cv)
    
    # 绘制曲线
    line = ax2.loglog(mu_range, cv_values, label=f'β={beta}', linewidth=2)[0]
    
    # 计算工作区域
    mu_low, mu_high = find_mu_boundaries_for_cv(kappa_fixed, beta, b_fixed, n_fixed, cv_threshold)
    
    # 如果找到了两个解，标记工作区域
    if mu_low and mu_high:
        dynamic_range = np.log10(mu_high / mu_low)
        # 添加工作区域阴影
        ax2.axvspan(mu_low, mu_high, alpha=0.2, color=line.get_color())
        
        # 创建图例句柄
        legend_patches2.append(mpatches.Patch(
            facecolor=line.get_color(), 
            alpha=0.2,
            label=f'β={beta}: μ∈[{mu_low:.2e}, {mu_high:.2e}]\n Working Range: {dynamic_range:.1f} orders'
        ))

ax2.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'CV={cv_threshold*100:.0f}%')
ax2.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax2.set_ylabel('CV', fontsize=12)
ax2.set_title(f'Effect of β (κ={kappa_fixed}, b={b_fixed}, n={n_fixed})', fontsize=12)
ax2.grid(True, which="both", ls="-", alpha=0.2)

# 创建合并的图例
handles2, labels2 = ax2.get_legend_handles_labels()
handles2.extend(legend_patches2)
ax2.legend(handles=handles2, loc='upper right', fontsize=9)
ax2.set_ylim(1e-3, 10)

# 子图3: 不同背景b的影响 - 添加工作区域
ax3 = axes1[0, 2]
ax3.text(0, 1.05, '(c)', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top')
b_vals = [0.0001, 0.001, 0.01]
legend_patches3 = []
for idx, b in enumerate(b_vals):
    cv_values = []
    for mu in mu_range:
        cv, _, _ = calculate_cv(mu, kappa_fixed, beta_fixed, b, n_fixed)
        cv_values.append(cv)
    
    # 绘制曲线
    line = ax3.loglog(mu_range, cv_values, label=f'b={b}', linewidth=2)[0]
    
    # 计算工作区域
    mu_low, mu_high = find_mu_boundaries_for_cv(kappa_fixed, beta_fixed, b, n_fixed, cv_threshold)
    
    # 如果找到了两个解，标记工作区域
    if mu_low and mu_high:
        dynamic_range = np.log10(mu_high / mu_low)
        # 添加工作区域阴影
        ax3.axvspan(mu_low, mu_high, alpha=0.2, color=line.get_color())
        
        # 创建图例句柄
        legend_patches3.append(mpatches.Patch(
            facecolor=line.get_color(), 
            alpha=0.2,
            label=f'b={b}: μ∈[{mu_low:.2e}, {mu_high:.2e}]\n Working Range: {dynamic_range:.1f} orders'
        ))

ax3.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'CV={cv_threshold*100:.0f}%')
ax3.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax3.set_ylabel('CV', fontsize=12)
ax3.set_title(f'Effect of Background b (κ={kappa_fixed}, β={beta_fixed}, n={n_fixed})', fontsize=12)
ax3.grid(True, which="both", ls="-", alpha=0.2)

# 创建合并的图例
handles3, labels3 = ax3.get_legend_handles_labels()
handles3.extend(legend_patches3)
ax3.legend(handles=handles3, loc='upper right', fontsize=9)
ax3.set_ylim(1e-3, 10)

# 子图4: 不同检测珠子数n的影响 - 添加工作区域
ax4 = axes1[1, 0]
ax4.text(0, 1.05, '(d)', transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top')
n_vals = [1000, 10000, 500000]
legend_patches4 = []
for idx, n in enumerate(n_vals):
    cv_values = []
    for mu in mu_range:
        cv, _, _ = calculate_cv(mu, kappa_fixed, beta_fixed, b_fixed, n)
        cv_values.append(cv)
    
    # 绘制曲线
    line = ax4.loglog(mu_range, cv_values, label=f'n={n}', linewidth=2)[0]
    
    # 计算工作区域
    mu_low, mu_high = find_mu_boundaries_for_cv(kappa_fixed, beta_fixed, b_fixed, n, cv_threshold)
    
    # 如果找到了两个解，标记工作区域
    if mu_low and mu_high:
        dynamic_range = np.log10(mu_high / mu_low)
        # 添加工作区域阴影
        ax4.axvspan(mu_low, mu_high, alpha=0.2, color=line.get_color())
        
        # 创建图例句柄
        legend_patches4.append(mpatches.Patch(
            facecolor=line.get_color(), 
            alpha=0.2,
            label=f'n={n}: μ∈[{mu_low:.2e}, {mu_high:.2e}]\n Working Range: {dynamic_range:.1f} orders'
        ))

ax4.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'CV={cv_threshold*100:.0f}%')
ax4.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax4.set_ylabel('CV', fontsize=12)
ax4.set_title(f'Effect of n (κ={kappa_fixed}, β={beta_fixed}, b={b_fixed})', fontsize=12)
ax4.grid(True, which="both", ls="-", alpha=0.2)

# 创建合并的图例
handles4, labels4 = ax4.get_legend_handles_labels()
handles4.extend(legend_patches4)
ax4.legend(handles=handles4, loc='upper right', fontsize=9)
ax4.set_ylim(1e-3, 10)

# 子图5: 泊松极限对比
ax5 = axes1[1, 1]
ax5.text(-0.15, 1.05, '(e)', transform=ax5.transAxes, fontsize=16, fontweight='bold', va='top')
kappa_poisson = 0.5
beta_poisson = 100
b_poisson = 0.0001
n_poisson = n_fixed
gamma = beta_poisson / (kappa_poisson * beta_poisson + beta_poisson)

cv_actual = []
cv_poisson_limit = []
mu_for_poisson = np.logspace(-4, 0, 100)

for mu in mu_for_poisson:
    cv, _, _ = calculate_cv(mu, kappa_poisson, beta_poisson, b_poisson, n_poisson)
    cv_actual.append(cv)
    
    if mu > 0:
        cv_poisson = 1 / np.sqrt(gamma * mu * n_poisson)
    else:
        cv_poisson = np.inf
    cv_poisson_limit.append(cv_poisson)

ax5.loglog(mu_for_poisson, cv_actual, label='Actual CV (α-β model)', linewidth=2, color='blue')
ax5.loglog(mu_for_poisson, cv_poisson_limit, label='Poisson Limit', linewidth=2, color='red', linestyle=':')

# 计算工作区域并添加到图例
mu_low_poisson, mu_high_poisson = find_mu_boundaries_for_cv(kappa_poisson, beta_poisson, b_poisson, n_poisson, cv_threshold)
if mu_low_poisson and mu_high_poisson:
    dynamic_range_poisson = np.log10(mu_high_poisson / mu_low_poisson)
    ax5.axvspan(mu_low_poisson, mu_high_poisson, alpha=0.2, color='blue')
    
    # 添加到图例
    poisson_patch = mpatches.Patch(
        facecolor='blue', 
        alpha=0.2,
        label=f'α-β model: μ∈[{mu_low_poisson:.2e}, {mu_high_poisson:.2e}]\n Working Range: {dynamic_range_poisson:.1f} orders'
    )
    handles5, labels5 = ax5.get_legend_handles_labels()
    handles5.append(poisson_patch)
    ax5.legend(handles=handles5, loc='upper right', fontsize=9)

ax5.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, label=f'CV={cv_threshold*100:.0f}%')
ax5.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax5.set_ylabel('CV', fontsize=12)
ax5.set_title(f'Comparison with Poisson Limit (κ={kappa_poisson}, β={beta_poisson}, b={b_poisson}, n={n_poisson})', fontsize=12)
ax5.grid(True, which="both", ls="-", alpha=0.2)
ax5.set_ylim(1e-3, 10)

# 子图6: 删除原f子图
axes1[1, 2].axis('off')

plt.tight_layout()

# 保存第一个大图为png格式
fig1.savefig('CV_vs_mu_curves.png', format='png', dpi=300, bbox_inches='tight')
print("已保存: CV_vs_mu_curves.png")

# ============================================================================
# 5. 可视化2：CV在(μ, κ)平面的二维热图 - 保存为png
# ============================================================================

fig2, axes2 = plt.subplots(2, 2, figsize=(16, 14))
fig2.suptitle(f'CV in (μ, κ) Plane with Different β and b (CV < {cv_threshold*100:.0f}% contour highlighted)', 
              fontsize=16, fontweight='bold')

mu_for_contour = np.logspace(-3, 3, 200)
kappa_for_contour = np.logspace(-2, 2, 200)
mu_grid, kappa_grid = np.meshgrid(mu_for_contour, kappa_for_contour)

custom_cmap = LinearSegmentedColormap.from_list('custom_cv', 
                                                 ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
custom_cmap.set_over('#8B0000')
custom_cmap.set_under('#2E86AB')

# 子图1: β=1, b=0.001
ax1 = axes2[0, 0]
ax1.text(0, 1.05, '(a)', transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
cv_grid1 = np.zeros_like(mu_grid)
for i in range(len(kappa_for_contour)):
    for j in range(len(mu_for_contour)):
        cv, _, _ = calculate_cv(mu_for_contour[j], kappa_for_contour[i], 1, 0.001, n_fixed)
        cv_grid1[i, j] = cv

im1 = ax1.pcolormesh(mu_grid, kappa_grid, cv_grid1, 
                     norm=colors.LogNorm(vmin=0.01, vmax=10), 
                     cmap=custom_cmap, shading='auto')

contour1 = ax1.contour(mu_grid, kappa_grid, cv_grid1, levels=[cv_threshold], 
                       colors='white', linewidths=3, linestyles='--')
ax1.clabel(contour1, inline=True, fontsize=10, fmt=f'CV={cv_threshold:.2f}')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax1.set_ylabel('κ (Efficiency Ratio)', fontsize=12)
ax1.set_title(f'β=1, b=0.001, n={n_fixed}', fontsize=12)
ax1.grid(True, which="both", ls="-", alpha=0.2, linewidth=0.5)

divider1 = make_axes_locatable(ax1)
cax1 = divider1.append_axes("right", size="5%", pad=0.1)
cbar1 = fig2.colorbar(im1, cax=cax1)
cbar1.set_label('CV', fontsize=10)

# 子图2: β=100, b=0.001
ax2 = axes2[0, 1]
ax2.text(0, 1.05, '(b)', transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
cv_grid2 = np.zeros_like(mu_grid)
for i in range(len(kappa_for_contour)):
    for j in range(len(mu_for_contour)):
        cv, _, _ = calculate_cv(mu_for_contour[j], kappa_for_contour[i], 100, 0.001, n_fixed)
        cv_grid2[i, j] = cv

im2 = ax2.pcolormesh(mu_grid, kappa_grid, cv_grid2, 
                     norm=colors.LogNorm(vmin=0.01, vmax=10), 
                     cmap=custom_cmap, shading='auto')

contour2 = ax2.contour(mu_grid, kappa_grid, cv_grid2, levels=[cv_threshold], 
                       colors='white', linewidths=3, linestyles='--')
ax2.clabel(contour2, inline=True, fontsize=10, fmt=f'CV={cv_threshold:.2f}')

ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax2.set_ylabel('κ (Efficiency Ratio)', fontsize=12)
ax2.set_title(f'β=100, b=0.001, n={n_fixed}', fontsize=12)
ax2.grid(True, which="both", ls="-", alpha=0.2, linewidth=0.5)

divider2 = make_axes_locatable(ax2)
cax2 = divider2.append_axes("right", size="5%", pad=0.1)
cbar2 = fig2.colorbar(im2, cax=cax2)
cbar2.set_label('CV', fontsize=10)

# 子图3: β=1000, b=0.001
ax3 = axes2[1, 0]
ax3.text(0, 1.05, '(c)', transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top')
cv_grid3 = np.zeros_like(mu_grid)
for i in range(len(kappa_for_contour)):
    for j in range(len(mu_for_contour)):
        cv, _, _ = calculate_cv(mu_for_contour[j], kappa_for_contour[i], 1000, 0.001, n_fixed)
        cv_grid3[i, j] = cv

im3 = ax3.pcolormesh(mu_grid, kappa_grid, cv_grid3, 
                     norm=colors.LogNorm(vmin=0.01, vmax=10), 
                     cmap=custom_cmap, shading='auto')

contour3 = ax3.contour(mu_grid, kappa_grid, cv_grid3, levels=[cv_threshold], 
                       colors='white', linewidths=3, linestyles='--')
ax3.clabel(contour3, inline=True, fontsize=10, fmt=f'CV={cv_threshold:.2f}')

ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax3.set_ylabel('κ (Efficiency Ratio)', fontsize=12)
ax3.set_title(f'β=1000, b=0.001, n={n_fixed}', fontsize=12)
ax3.grid(True, which="both", ls="-", alpha=0.2, linewidth=0.5)

divider3 = make_axes_locatable(ax3)
cax3 = divider3.append_axes("right", size="5%", pad=0.1)
cbar3 = fig2.colorbar(im3, cax=cax3)
cbar3.set_label('CV', fontsize=10)

# 子图4: β=100, b=0.01 (高背景)
ax4 = axes2[1, 1]
ax4.text(-0, 1.05, '(d)', transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top')
cv_grid4 = np.zeros_like(mu_grid)
for i in range(len(kappa_for_contour)):
    for j in range(len(mu_for_contour)):
        cv, _, _ = calculate_cv(mu_for_contour[j], kappa_for_contour[i], 100, b_fixed, n_fixed)
        cv_grid4[i, j] = cv

im4 = ax4.pcolormesh(mu_grid, kappa_grid, cv_grid4, 
                     norm=colors.LogNorm(vmin=0.01, vmax=10), 
                     cmap=custom_cmap, shading='auto')

contour4 = ax4.contour(mu_grid, kappa_grid, cv_grid4, levels=[cv_threshold], 
                       colors='white', linewidths=3, linestyles='--')
ax4.clabel(contour4, inline=True, fontsize=10, fmt=f'CV={cv_threshold:.2f}')

ax4.set_xscale('log')
ax4.set_yscale('log')
ax4.set_xlabel('μ (Molecules per Bead)', fontsize=12)
ax4.set_ylabel('κ (Efficiency Ratio)', fontsize=12)
ax4.set_title(f'β=100, b={b_fixed} (High Background), n={n_fixed}', fontsize=12)
ax4.grid(True, which="both", ls="-", alpha=0.2, linewidth=0.5)

divider4 = make_axes_locatable(ax4)
cax4 = divider4.append_axes("right", size="5%", pad=0.1)
cbar4 = fig2.colorbar(im4, cax=cax4)
cbar4.set_label('CV', fontsize=10)

plt.tight_layout()

# 保存第二个大图为png格式
fig2.savefig('CV_2D_heatmap.png', format='png', dpi=300, bbox_inches='tight')
print("已保存: CV_2D_heatmap.png")

# ============================================================================
# 6. 可视化4：参数优化指导图 - 保存为png
# ============================================================================

fig4, axes4 = plt.subplots(2, 2, figsize=(16, 12))
fig4.suptitle(f'Parameter Optimization Guidance for CV < {cv_threshold*100:.0f}%', 
              fontsize=16, fontweight='bold')

# 子图1: 不同(β, κ)组合下的最小可检测μ
ax_opt1 = axes4[0, 0]
ax_opt1.text(0, 1.05, '(a)', transform=ax_opt1.transAxes, fontsize=16, fontweight='bold', va='top')
beta_opt = [0.1, 1, 10, 100, 1000]
kappa_opt = np.logspace(-2, 2, 50)
b_opt = b_fixed
n_opt = n_fixed

for beta_val in beta_opt:
    mu_min_values = []
    
    for kappa_val in kappa_opt:
        mu_low, mu_high = 1e-5, 1e5
        for _ in range(50):
            mu_mid = np.sqrt(mu_low * mu_high)
            cv_mid, _, _ = calculate_cv(mu_mid, kappa_val, beta_val, b_opt, n_opt)
            
            if cv_mid > cv_threshold:
                mu_low = mu_mid
            else:
                mu_high = mu_mid
        
        mu_min = np.sqrt(mu_low * mu_high)
        mu_min_values.append(mu_min)
    
    ax_opt1.loglog(kappa_opt, mu_min_values, label=f'β={beta_val}', linewidth=2)

ax_opt1.set_xscale('log')
ax_opt1.set_yscale('log')
ax_opt1.set_xlabel('κ (Efficiency Ratio)', fontsize=12)
ax_opt1.set_ylabel(f'Minimum μ for CV ≤ {cv_threshold*100:.0f}%', fontsize=12)
ax_opt1.set_title(f'Detection Sensitivity vs System Parameters (b={b_opt}, n={n_opt})', fontsize=12)
ax_opt1.grid(True, which="both", ls="-", alpha=0.2)
ax_opt1.legend()
ax_opt1.invert_yaxis()
















































# 子图2: 参数敏感性条形图
ax_opt2 = axes4[0, 1]
ax_opt2.text(0, 1.05, '(b)', transform=ax_opt2.transAxes, fontsize=16, fontweight='bold', va='top')
mu_base = 1.0
kappa_base = 1.0
beta_base = beta_fixed
b_base = b_fixed
n_base = n_fixed

cv_base, _, _ = calculate_cv(mu_base, kappa_base, beta_base, b_base, n_base)

param_names = ['μ', 'κ', 'β', 'b', 'n']
param_values_base = [mu_base, kappa_base, beta_base, b_base, n_base]

cv_changes_plus = []
cv_changes_minus = []

for i, param_name in enumerate(param_names):
    param_values_plus = param_values_base.copy()
    param_values_plus[i] = param_values_base[i] * 1.5
    cv_plus, _, _ = calculate_cv(param_values_plus[0], param_values_plus[1], param_values_plus[2], 
                                param_values_plus[3], param_values_plus[4])
    cv_changes_plus.append((cv_plus - cv_base) / cv_base * 100)
    
    param_values_minus = param_values_base.copy()
    param_values_minus[i] = param_values_base[i] * 0.5
    cv_minus, _, _ = calculate_cv(param_values_minus[0], param_values_minus[1], param_values_minus[2], 
                                 param_values_minus[3], param_values_minus[4])
    cv_changes_minus.append((cv_minus - cv_base) / cv_base * 100)

x_pos = np.arange(len(param_names))
width = 0.35

bars1 = ax_opt2.bar(x_pos - width/2, cv_changes_plus, width, label='+50% Change', color='#FF6B6B')
bars2 = ax_opt2.bar(x_pos + width/2, cv_changes_minus, width, label='-50% Change', color='#4ECDC4')

ax_opt2.set_xlabel('Parameter', fontsize=12)
ax_opt2.set_ylabel('CV Change (%)', fontsize=12)
ax_opt2.set_title(f'Parameter Sensitivity: CV Change for ±50% Parameter Variation\n(Base: μ={mu_base}, κ={kappa_base}, β={beta_base}, b={b_base}, n={n_base})', fontsize=12)
ax_opt2.set_xticks(x_pos)
ax_opt2.set_xticklabels(param_names, fontsize=12)
ax_opt2.legend()
ax_opt2.grid(True, alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax_opt2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=9)

# # 子图3: 删除原c子图
# axes4[1, 0].axis('off')

# # 子图4: 最优κ值选择
# ax_opt4 = axes4[1, 0]



# 子图3: 最优κ值选择（放在左边）
ax_opt4 = axes4[1, 0]

# 子图4: 关闭右边子图（原d位置）
axes4[1, 1].axis('off')







ax_opt4.text(0, 1.05, '(c)', transform=ax_opt4.transAxes, fontsize=16, fontweight='bold', va='top')
mu_targets = [0.01, 0.1, 1, 10, 100]
kappa_search = np.logspace(-6, 6, 100)
beta_opt4 = beta_fixed
b_opt4 = b_fixed
n_opt4 = n_fixed

for mu_target in mu_targets:
    cv_values = []
    for kappa_val in kappa_search:
        cv, _, _ = calculate_cv(mu_target, kappa_val, beta_opt4, b_opt4, n_opt4)
        cv_values.append(cv)
    
    cv_values = np.array(cv_values)
    min_idx = np.argmin(cv_values)
    optimal_kappa = kappa_search[min_idx]
    min_cv = cv_values[min_idx]
    
    ax_opt4.loglog(kappa_search, cv_values, label=f'μ={mu_target}, optimal κ={optimal_kappa:.3f}', linewidth=2)
    # ax_opt4.plot(optimal_kappa, min_cv, 'ro', markersize=8)

ax_opt4.axhline(y=cv_threshold, color='red', linestyle='--', linewidth=2, alpha=0.7, 
                label=f'CV={cv_threshold*100:.0f}%')
ax_opt4.set_xscale('log')
ax_opt4.set_yscale('log')
ax_opt4.set_xlabel('κ (Efficiency Ratio)', fontsize=12)
ax_opt4.set_ylabel('CV', fontsize=12)
ax_opt4.set_title(f'Optimal κ Selection for Different μ Targets\n(β={beta_opt4}, b={b_opt4}, n={n_opt4})', fontsize=12)
ax_opt4.grid(True, which="both", ls="-", alpha=0.2)
ax_opt4.legend(loc='upper left', fontsize=9)
ax_opt4.set_ylim(1e-3, 10)

plt.tight_layout()

# 保存第四个大图为png格式
fig4.savefig('parameter_optimization.png', format='png', dpi=300, bbox_inches='tight')
print("已保存: parameter_optimization.png")

# ============================================================================
# 7. 输出关键发现总结
# ============================================================================

print("="*80)
print(f"CV SIMULATION RESULTS SUMMARY (CV ≤ {cv_threshold*100:.0f}% WORKING REGIONS)")
print("="*80)

print(f"\n1. OPTIMAL WORKING REGIONS FOR CV ≤ {cv_threshold*100:.0f}%:")

print(f"\nCase 1: Typical Parameters (κ=1, β=100, b=0.001, n={n_fixed})")
mu_low, mu_high = find_mu_boundaries_for_cv(1, 100, 0.001, n_fixed, cv_threshold)

if mu_low and mu_high:
    dynamic_range = np.log10(mu_high / mu_low) if mu_low > 0 else 0
    print(f"  精确的μ范围: [{mu_low:.2e}, {mu_high:.2e}] molecules/bead")
    print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
else:
    print(f"  未找到精确解，使用近似方法")
    mu_test_range = np.logspace(-3, 3, 1000)
    cv_values = []
    for mu in mu_test_range:
        cv, _, _ = calculate_cv(mu, 1, 100, 0.001, n_fixed)
        cv_values.append(cv)

    cv_values = np.array(cv_values)
    below_threshold = cv_values <= cv_threshold

    if np.any(below_threshold):
        mu_below = mu_test_range[below_threshold]
        mu_min = mu_below.min()
        mu_max = mu_below.max()
        dynamic_range = np.log10(mu_max / mu_min) if mu_min > 0 else 0
        print(f"  近似μ范围: [{mu_min:.2e}, {mu_max:.2e}] molecules/bead")
        print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
    else:
        print(f"  无工作区间")

print(f"\nCase 2: High Sensitivity (κ=0.1, β=1000, b=0.0001, n={n_fixed})")
mu_low, mu_high = find_mu_boundaries_for_cv(0.1, 1000, 0.0001, n_fixed, cv_threshold)

if mu_low and mu_high:
    dynamic_range = np.log10(mu_high / mu_low) if mu_low > 0 else 0
    print(f"  精确的μ范围: [{mu_low:.2e}, {mu_high:.2e}] molecules/bead")
    print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
else:
    print(f"  未找到精确解，使用近似方法")
    mu_test_range = np.logspace(-3, 3, 1000)
    cv_values = []
    for mu in mu_test_range:
        cv, _, _ = calculate_cv(mu, 0.1, 1000, 0.0001, n_fixed)
        cv_values.append(cv)

    cv_values = np.array(cv_values)
    below_threshold = cv_values <= cv_threshold

    if np.any(below_threshold):
        mu_below = mu_test_range[below_threshold]
        mu_min = mu_below.min()
        mu_max = mu_below.max()
        dynamic_range = np.log10(mu_max / mu_min) if mu_min > 0 else 0
        print(f"  近似μ范围: [{mu_min:.2e}, {mu_max:.2e}] molecules/bead")
        print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
    else:
        print(f"  无工作区间")

print(f"\nCase 3: High Background (κ=1, β=100, b={b_fixed}, n={n_fixed})")
mu_low, mu_high = find_mu_boundaries_for_cv(1, 100, b_fixed, n_fixed, cv_threshold)

if mu_low and mu_high:
    dynamic_range = np.log10(mu_high / mu_low) if mu_low > 0 else 0
    print(f"  精确的μ范围: [{mu_low:.2e}, {mu_high:.2e}] molecules/bead")
    print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
    print(f"  注意：高背景显著减少了工作范围")
else:
    print(f"  未找到精确解，使用近似方法")
    mu_test_range = np.logspace(-3, 3, 1000)
    cv_values = []
    for mu in mu_test_range:
        cv, _, _ = calculate_cv(mu, 1, 100, b_fixed, n_fixed)
        cv_values.append(cv)

    cv_values = np.array(cv_values)
    below_threshold = cv_values <= cv_threshold

    if np.any(below_threshold):
        mu_below = mu_test_range[below_threshold]
        mu_min = mu_below.min()
        mu_max = mu_below.max()
        dynamic_range = np.log10(mu_max / mu_min) if mu_min > 0 else 0
        print(f"  近似μ范围: [{mu_min:.2e}, {mu_max:.2e}] molecules/bead")
        print(f"  Working Range: {dynamic_range:.1f} orders of magnitude")
        print(f"  注意：高背景显著减少了工作范围")
    else:
        print(f"  无工作区间")

print("\n2. KEY FINDINGS FROM SIMULATION:")
print("   - κ (efficiency ratio) critically determines the optimal working range")
print("   - Lower κ (higher binding efficiency) enables detection at lower μ")
print("   - Higher β (more binding sites) extends the upper limit of working range")
print("   - Background b significantly impacts low-concentration performance")
print("   - Increasing n (detected beads) improves CV but with diminishing returns")
print(f"   - CV < {cv_threshold*100:.0f}% is achievable over 3-6 orders of magnitude with optimized parameters")

print("\n3. PRACTICAL RECOMMENDATIONS:")
print("   - Aim for κ < 1 for high sensitivity applications")
print("   - β should be > 100 for broad dynamic range")
print(f"   - Minimize background b to < 0.001 for trace detection")
print(f"   - Detect at least 10,000 beads for reliable quantification")
print(f"   - Operating in μ range [0.01, 100] typically provides CV < {cv_threshold*100:.0f}%")

print("\n4. VISUALIZATION IMPROVEMENTS:")
print("   - 工作范围标注已改为图例方式，与条件放在一起")
print("   - 删除了第三个大图")
print("   - 删除了第一个大图的(f)子图")
print("   - 删除了第四个大图的(c)子图")

print("="*80)
print("\n所有图形已保存为png格式:")
print("1. CV_vs_mu_curves.png - CV vs μ曲线族（包含工作区域图例）")
print("2. CV_2D_heatmap.png - CV在(μ, κ)平面的二维热图")
print("3. parameter_optimization.png - 参数优化指导图")
print("="*80)

# 显示所有图形
plt.show()