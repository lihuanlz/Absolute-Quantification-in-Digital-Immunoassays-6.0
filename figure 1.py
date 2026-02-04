# -*- coding: utf-8 -*-
"""
Created on Fri Jan  9 09:28:54 2026

@author: lihuan
"""

# -*- coding: utf-8 -*-
"""
3D Visualization of α-β Degradation Phenomenon - Fixed κ values, varying β values
Detailed color bar annotations added for better interpretation
LaTeX formatting for mathematical symbols
SVG output for vector graphics
All probability axes (P_pos, p, P_specific) fixed to [0,1] range for consistent visualization

修改说明：
1. 将子图(e)从展示P_pos vs β改为展示p vs β，避免与子图(f)重复
2. 将子图(c)从展示P_pos的填充等高线图改为展示p的填充等高线图，避免与子图(b)重复
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import os
from datetime import datetime

# 创建输出目录
output_dir = "svg_outputs"
os.makedirs(output_dir, exist_ok=True)

# 设置使用LaTeX渲染数学公式（简化版）
plt.rcParams.update({
    'text.usetex': False,  # 不使用LaTeX渲染，使用mathtext
    'mathtext.default': 'regular',
    'font.family': 'serif',
    'font.size': 10,
    'savefig.dpi': 400,  # SVG已经是矢量，但DPI影响其他格式
    'svg.fonttype': 'path',  # 字体嵌入为路径，确保可移植性
})

def calculate_p(mu, kappa, beta):
    """Calculate p value"""
    alpha = kappa * beta
    A = alpha + beta + mu
    discriminant = A**2 - 4 * beta * mu
    
    # Numerical stability handling
    if discriminant < 0:
        discriminant = 0.0
    
    sqrt_disc = np.sqrt(discriminant)
    
    # Choose numerically stable formula
    if mu < beta:
        p = (A - sqrt_disc) / (2 * beta)
    else:
        p = 2 * mu / (A + sqrt_disc)
    
    return max(0.0, min(1.0, p))

def calculate_P_specific(p, beta):
    """Calculate P_specific with numerical stability"""
    if p >= 1 - 1e-12:
        return 1.0
    elif p <= 1e-12:
        return beta * p
    
    # Use logarithmic form to avoid numerical issues
    log_term = beta * np.log1p(-p)  # log1p computes log(1-p) more accurately
    return -np.expm1(log_term)  # expm1(x) = exp(x)-1

def calculate_P_pos(mu, kappa, beta, b=0.01):
    """Calculate total positive probability"""
    p = calculate_p(mu, kappa, beta)
    P_specific = calculate_P_specific(p, beta)
    P_pos = b + (1 - b) * P_specific
    return P_pos, p, P_specific

def plot_3d_surface_kappa_fixed(kappa_values, beta_range, mu_range, b=0.01, figsize=(12, 12), save_svg=True):
    """
    Plot 3D surfaces: Fixed κ values, varying β and μ
    All probability axes fixed to [0,1] range
    """
    
    # Create β and μ grids
    beta_min, beta_max, n_beta = beta_range
    mu_min, mu_max, n_mu = mu_range
    
    # Log-uniform β values
    beta_vals = np.logspace(np.log10(beta_min), np.log10(beta_max), n_beta)
    
    # Log-uniform μ values
    mu_vals = np.logspace(np.log10(mu_min), np.log10(mu_max), n_mu)
    
    beta_grid, mu_grid = np.meshgrid(beta_vals, mu_vals)
    
    # Create subplots
    n_kappa = len(kappa_values)
    fig = plt.figure(figsize=figsize)
    
    # 定义子图标签
    labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)', '(i)']
    
    for k, kappa in enumerate(kappa_values):
        # Calculate P_pos surface
        P_pos_surface = np.zeros_like(beta_grid)
        p_surface = np.zeros_like(beta_grid)
        P_specific_surface = np.zeros_like(beta_grid)
        
        for i in range(n_mu):
            for j in range(n_beta):
                beta = beta_grid[i, j]
                mu = mu_grid[i, j]
                P_pos, p, P_specific = calculate_P_pos(mu, kappa, beta, b)
                P_pos_surface[i, j] = P_pos
                p_surface[i, j] = p
                P_specific_surface[i, j] = P_specific
        
        # 1. P_pos 3D surface plot - FIXED to [0,1] range
        ax1 = fig.add_subplot(3, n_kappa, k+1, projection='3d')
        ax1.text2D(-0.15, 1, labels[k], transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
        surf1 = ax1.plot_surface(np.log10(beta_grid), np.log10(mu_grid), P_pos_surface,
                               cmap='viridis', alpha=1, linewidth=0, antialiased=True)
        ax1.set_xlabel('log$_{10}$(β)', fontsize=12)
        ax1.set_ylabel('log$_{10}$(μ)', fontsize=12)
        ax1.set_zlabel('P$_{pos}$', fontsize=12)
        ax1.set_title(f'κ = {kappa}\nP$_{{pos}}$ Surface', fontsize=15)
        ax1.view_init(30, -45-90+20)
        ax1.set_zlim(0, 1)  # FIXED: Always show [0,1] range
        
        # 2. p 3D surface plot - FIXED to [0,1] range
        ax2 = fig.add_subplot(3, n_kappa, k+n_kappa+1, projection='3d')
        ax2.text2D(-0.15, 1, labels[k+3], transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
        surf2 = ax2.plot_surface(np.log10(beta_grid), np.log10(mu_grid), p_surface,
                               cmap='viridis', alpha=1, linewidth=0, antialiased=True)
        ax2.set_xlabel('log$_{10}$(β)', fontsize=12)
        ax2.set_ylabel('log$_{10}$(μ)', fontsize=12)
        ax2.set_zlabel('p', fontsize=12)
        ax2.set_title(f'κ = {kappa}\nSite Occupancy Probability (p)', fontsize=15)
        ax2.view_init(30, -45-90+20)
        ax2.set_zlim(0, 1)  # FIXED: Always show [0,1] range
        
        # 3. P_specific 3D surface plot - FIXED to [0,1] range
        ax3 = fig.add_subplot(3, n_kappa, k+2*n_kappa+1, projection='3d')
        ax3.text2D(-0.15, 1, labels[k+6], transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top')
        surf3 = ax3.plot_surface(np.log10(beta_grid), np.log10(mu_grid), P_specific_surface,
                               cmap='viridis', alpha=1, linewidth=0, antialiased=True)
        ax3.set_xlabel('log$_{10}$(β)', fontsize=12)
        ax3.set_ylabel('log$_{10}$(μ)', fontsize=12)
        ax3.set_zlabel('P$_{specific}$', fontsize=12)
        ax3.set_title(f'κ = {kappa}\nSpecific Positive Probability', fontsize=15)
        ax3.view_init(30, -45-90+20)
        ax3.set_zlim(0, 1)  # FIXED: Always show [0,1] range
    
    plt.suptitle(f'                                           3D Visualization of α-β Degradation Phenomenon (Background b={b})                                           ', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(pad=3.0, h_pad=2.0, w_pad=1.0)
    
    # 保存为SVG
    if save_svg:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"3d_surface_kappa_fixed_fixed_range_{timestamp}.svg")
        fig.savefig(filename, format='svg', bbox_inches='tight')
        print(f"Saved 3D surface plot as: {filename}")
    
    plt.show()
    
    return fig

def plot_contour_and_projection(kappa_fixed=10, beta_range=(1, 10000, 50), mu_range=(1e-3, 1e4, 50), b=0.01, save_svg=True):
    """
    Plot contour and projection plots
    All probability axes fixed to [0,1] range
    
    修改说明：
    1. 将子图(e)从展示P_pos vs β改为展示p vs β，避免与子图(f)重复
    2. 将子图(c)从展示P_pos的填充等高线图改为展示p的填充等高线图，避免与子图(b)重复
    """
    
    # Create β and μ grids
    beta_min, beta_max, n_beta = beta_range
    mu_min, mu_max, n_mu = mu_range
    
    beta_vals = np.logspace(np.log10(beta_min), np.log10(beta_max), n_beta)
    mu_vals = np.logspace(np.log10(mu_min), np.log10(mu_max), n_mu)
    
    beta_grid, mu_grid = np.meshgrid(beta_vals, mu_vals)
    
    # Calculate P_pos surface and p surface
    P_pos_surface = np.zeros_like(beta_grid)
    p_surface = np.zeros_like(beta_grid)
    
    for i in range(n_mu):
        for j in range(n_beta):
            beta = beta_grid[i, j]
            mu = mu_grid[i, j]
            P_pos, p, _ = calculate_P_pos(mu, kappa_fixed, beta, b)
            P_pos_surface[i, j] = P_pos
            p_surface[i, j] = p
    
    # Create figure
    fig = plt.figure(figsize=(16, 10))
    
    # 定义子图标签
    labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
    
    # 1. 3D surface plot - FIXED to [0,1] range
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.text2D(-0.15, 1.05, labels[0], transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
    surf1 = ax1.plot_surface(np.log10(beta_grid), np.log10(mu_grid), P_pos_surface,
                           cmap='viridis', alpha=0.8, linewidth=0.5, antialiased=True)
    ax1.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax1.set_ylabel('log$_{10}$(μ)', fontsize=11)
    ax1.set_zlabel('P$_{pos}$', fontsize=11)
    ax1.set_title(f'3D Surface: P$_{{pos}}$ vs (β, μ)', fontsize=12)
    ax1.view_init(30, -45-90)
    ax1.set_zlim(0, 1)  # FIXED: Always show [0,1] range
    cbar1 = fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=10)
    cbar1.set_label('P$_{pos}$', fontsize=10)
    
    # 2. Contour plot of P_pos - FIXED to [0,1] range
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.text(-0.15, 1.05, labels[1], transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
    contour_levels = np.linspace(0, 1, 21)  # 0 to 1 with 20 levels
    contour = ax2.contour(np.log10(beta_grid), np.log10(mu_grid), P_pos_surface, 
                         levels=contour_levels, cmap='viridis')
    ax2.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax2.set_ylabel('log$_{10}$(μ)', fontsize=11)
    ax2.set_title(f'Contour Plot: Lines of Constant P$_{{pos}}$\nκ = {kappa_fixed}', fontsize=12)
    ax2.grid(True, alpha=0.3)
    cbar2 = plt.colorbar(contour, ax=ax2)
    cbar2.set_label('P$_{pos}$ Value', fontsize=10)
    
    # 3. 修改为：Filled contour plot of p - 避免与子图(b)重复
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.text(-0.15, 1.05, labels[2], transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # 使用不同的颜色映射以区分P_pos和p
    contourf = ax3.contourf(np.log10(beta_grid), np.log10(mu_grid), p_surface, 
                           levels=contour_levels, cmap='plasma')
    ax3.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax3.set_ylabel('log$_{10}$(μ)', fontsize=11)
    ax3.set_title(f'Color Map: Site Occupancy p in β-μ Space\nκ = {kappa_fixed}', fontsize=12)
    ax3.set_ylim(np.log10(mu_min), np.log10(mu_max))
    cbar3 = plt.colorbar(contourf, ax=ax3)
    cbar3.set_label('Site Occupancy Probability p', fontsize=10)
    
    # 4. 2D slices at fixed β values - FIXED to [0,1] range
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.text(-0.15, 1.05, labels[3], transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top')
    beta_slice_indices = [0, n_beta//4, n_beta//2, 3*n_beta//4, n_beta-1]
    beta_slice_values = [beta_vals[i] for i in beta_slice_indices]
    
    for idx, beta_val in zip(beta_slice_indices, beta_slice_values):
        P_slice = P_pos_surface[:, idx]
        ax4.semilogx(mu_vals, P_slice, linewidth=2, 
                    label=f'β = {beta_val:.1e}')
    
    ax4.set_xlabel('Antigen Concentration μ', fontsize=11)
    ax4.set_ylabel('Total Positive Probability P$_{pos}$', fontsize=11)
    ax4.set_title(f'Dose-Response Curves at Fixed β Values\nκ = {kappa_fixed}', fontsize=12)
    ax4.set_ylim(0, 1)  # FIXED: Always show [0,1] range
    ax4.legend(fontsize=9, title='β = Binding Sites\nper Bead')
    ax4.grid(True, alpha=0.3)
    
    # 5. 修改为：p vs β at fixed μ values - 展示中间变量p
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.text(-0.15, 1.05, labels[4], transform=ax5.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # 从模拟范围均匀选取几个μ值
    mu_slice_indices = [0, n_mu//4, n_mu//2, 3*n_mu//4, n_mu-1]
    mu_slice_values = [mu_vals[i] for i in mu_slice_indices]
    
    # 对每个固定的μ值，计算p随β的变化
    for idx, mu_val in zip(mu_slice_indices, mu_slice_values):
        p_slice = p_surface[idx, :]  # 直接从之前计算好的p_surface中取数据
        ax5.semilogx(beta_vals, p_slice, linewidth=2, 
                    label=f'μ = {mu_val:.1e}')
    
    ax5.set_xlabel('β (Binding Sites per Bead)', fontsize=11)
    ax5.set_ylabel('Site Occupancy Probability p', fontsize=11)
    ax5.set_title(f'p vs β at Fixed μ Concentrations\nκ = {kappa_fixed}', fontsize=12)
    ax5.set_ylim(0, 1)  # FIXED: Always show [0,1]范围
    ax5.legend(fontsize=9, title='μ = Antigen\nConcentration')
    ax5.grid(True, alpha=0.3)
    
    # 6. Degradation phenomenon analysis - FIXED to [0,1] range
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.text(-0.15, 1.05, labels[5], transform=ax6.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Calculate P_pos at specific μ points for different β values
    mu_test_points = [1e-3, 1e-1, 1, 10, 100, 1000]
    colors = plt.cm.Set1(np.linspace(0, 1, len(mu_test_points)))
    
    for mu_val, color in zip(mu_test_points, colors):
        P_beta = []
        for beta_val in beta_vals:
            P_pos, _, _ = calculate_P_pos(mu_val, kappa_fixed, beta_val, b)
            P_beta.append(P_pos)
        
        ax6.semilogx(beta_vals, P_beta, color=color, linewidth=2, 
                    label=f'μ = {mu_val:.1e}')
    
    ax6.set_xlabel('β (Binding Sites per Bead)', fontsize=12)
    ax6.set_ylabel('Total Positive Probability P$_{pos}$', fontsize=12)
    ax6.set_title(f'α-β Degradation Phenomenon Verification\nκ = {kappa_fixed}', fontsize=12)
    ax6.set_ylim(0, 1)  # FIXED: Always show [0,1] range
    ax6.legend(fontsize=9, ncol=2, title='Antigen\nConcentration μ')
    ax6.grid(True, alpha=0.3)
    
    plt.suptitle(f'Comprehensive Analysis of α-β Degradation Phenomenon (κ = {kappa_fixed}, b = {b})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存为SVG
    if save_svg:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"contour_projection_kappa_{kappa_fixed}_fixed_range_{timestamp}.svg")
        fig.savefig(filename, format='svg', bbox_inches='tight')
        print(f"Saved contour and projection plot as: {filename}")
    
    plt.show()
    
    return fig

def plot_parameter_space_analysis(save_svg=True):
    """
    Parameter space analysis: Show effect of different κ and β on system behavior
    Probability axes fixed to [0,1] range
    """
    
    # Create κ and β grids
    kappa_vals = np.logspace(-2, 2, 20)  # κ from 0.01 to 100
    beta_vals = np.logspace(0, 6, 20)    # β from 1 to 1e6
    
    mu_test = 100  # Fixed test μ value
    b = 0.01
    
    # Calculate p and P_pos for different (κ, β) combinations
    p_matrix = np.zeros((len(kappa_vals), len(beta_vals)))
    P_pos_matrix = np.zeros((len(kappa_vals), len(beta_vals)))
    
    for i, kappa in enumerate(kappa_vals):
        for j, beta in enumerate(beta_vals):
            alpha = kappa * beta
            p = calculate_p(mu_test, alpha, beta)
            P_specific = calculate_P_specific(p, beta)
            P_pos = b + (1 - b) * P_specific
            
            p_matrix[i, j] = p
            P_pos_matrix[i, j] = P_pos
    
    # Create figure
    fig = plt.figure(figsize=(15, 10))
    
    # 定义子图标签
    labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
    
    # 1. Contour plot of p - FIXED to [0,1] range
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.text(-0.15, 1.1, labels[0], transform=ax1.transAxes, fontsize=16, fontweight='bold', va='top')
    p_levels = np.linspace(0, 1, 21)  # 0 to 1 with 20 levels
    contour1 = ax1.contourf(np.log10(beta_vals), np.log10(kappa_vals), p_matrix, 
                           levels=p_levels, cmap='viridis')
    ax1.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax1.set_ylabel('log$_{10}$(κ)', fontsize=11)
    ax1.set_title(f'Site Occupancy Probability (p)\nμ = {mu_test} (Fixed)', fontsize=12)
    cbar1 = plt.colorbar(contour1, ax=ax1)
    cbar1.set_label('p', fontsize=10)
    
    # Add α-β degradation lines (fixed κ)
    kappa_fixed = 10
    ax1.axhline(np.log10(kappa_fixed), color='red', linestyle='--', alpha=0.7, linewidth=2)
    ax1.text(0.5, np.log10(kappa_fixed)+0.1, f'κ = {kappa_fixed}', 
            transform=ax1.transData, color='red', fontsize=10, ha='center')
    
    # 2. Contour plot of P_pos - FIXED to [0,1] range
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.text(-0.15, 1.1, labels[1], transform=ax2.transAxes, fontsize=16, fontweight='bold', va='top')
    P_pos_levels = np.linspace(0, 1, 21)  # 0 to 1 with 20 levels
    contour2 = ax2.contourf(np.log10(beta_vals), np.log10(kappa_vals), P_pos_matrix, 
                           levels=P_pos_levels, cmap='viridis')
    ax2.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax2.set_ylabel('log$_{10}$(κ)', fontsize=11)
    ax2.set_title(f'Total Positive Probability P$_{{pos}}$\nμ = {mu_test}, b = {b}', fontsize=12)
    cbar2 = plt.colorbar(contour2, ax=ax2)
    cbar2.set_label('P$_{pos}$', fontsize=10)
    ax2.axhline(np.log10(kappa_fixed), color='red', linestyle='--', alpha=0.7, linewidth=2)
    
    # 3. 3D surface: p vs (κ, β) - FIXED to [0,1] range
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.text2D(-0.15, 1.05, labels[2], transform=ax3.transAxes, fontsize=16, fontweight='bold', va='top')
    B, K = np.meshgrid(np.log10(beta_vals), np.log10(kappa_vals))
    surf3 = ax3.plot_surface(B, K, p_matrix, cmap='viridis', alpha=0.8)
    ax3.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax3.set_ylabel('log$_{10}$(κ)', fontsize=11)
    ax3.set_zlabel('p', fontsize=11)
    ax3.set_title(f'3D Surface of Site Occupancy p\nμ = {mu_test} (Fixed)', fontsize=12)
    ax3.view_init(30, 45)
    ax3.set_zlim(0, 1)  # FIXED: Always show [0,1] range
    cbar3 = fig.colorbar(surf3, ax=ax3, shrink=0.6, aspect=10)
    cbar3.set_label('p', fontsize=10)
    
    # 4. Contour plot of α values (α = κ×β) - Not a probability, keep as is
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.text(-0.15, 1.1, labels[3], transform=ax4.transAxes, fontsize=16, fontweight='bold', va='top')
    alpha_matrix = np.outer(kappa_vals, beta_vals)
    contour4 = ax4.contourf(np.log10(beta_vals), np.log10(kappa_vals), np.log10(alpha_matrix), 
                           levels=20, cmap='plasma')
    ax4.set_xlabel('log$_{10}$(β)', fontsize=11)
    ax4.set_ylabel('log$_{10}$(κ)', fontsize=11)
    ax4.set_title('Derived Parameter: log$_{10}$(α)', fontsize=12)
    cbar4 = plt.colorbar(contour4, ax=ax4)
    cbar4.set_label('log$_{10}$(α)', fontsize=10)
    
    # Add diagonal lines: Lines of constant α
    alpha_fixed = 1000
    for offset in [-1, 0, 1]:
        beta_for_fixed_alpha = alpha_fixed / kappa_vals
        ax4.plot(np.log10(beta_for_fixed_alpha), np.log10(kappa_vals), 
                'r--', alpha=0.5, linewidth=1)
    ax4.text(0.7, 0.1, f'α = {alpha_fixed}', 
            transform=ax4.transAxes, color='red', fontsize=9)
    
    # 5. System sensitivity analysis - FIXED to [0,1] range for sensitivity
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.text(-0.15, 1.1, labels[4], transform=ax5.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # Calculate low-concentration slope for different κ values
    beta_for_sensitivity = 1000  # Fixed β=1000
    mu_low = 0.1  # Low concentration
    
    sensitivities = []
    for kappa in kappa_vals:
        alpha = kappa * beta_for_sensitivity
        p = calculate_p(mu_low, alpha, beta_for_sensitivity)
        P_specific = calculate_P_specific(p, beta_for_sensitivity)
        # Low concentration approximation: P_pos ≈ b + (1-b)/(κ+1) * μ
        sensitivity = (1 - b) / (kappa + 1)
        sensitivities.append(sensitivity)
    
    ax5.semilogx(kappa_vals, sensitivities, 'b-', linewidth=2)
    ax5.set_xlabel('κ', fontsize=11)
    ax5.set_ylabel('Sensitivity (dP$_{pos}$/dμ)\nSlope at Low Concentration', fontsize=11)
    ax5.set_title(f'System Sensitivity vs κ\nβ = {beta_for_sensitivity} (Fixed)', fontsize=12)
    ax5.set_ylim(0, 1)  # FIXED: Sensitivity in [0,1] range
    ax5.grid(True, alpha=0.3)
    
    # Add sensitivity regions
    ax5.fill_between(kappa_vals, 0, sensitivities, alpha=0.3, color='blue', 
                    label='Sensitivity Region')
    ax5.text(0.01, 0.5, 'High Sensitivity\nSmall κ', transform=ax5.transAxes, 
            fontsize=9, color='darkblue', va='center')
    ax5.text(0.7, 0.1, 'Low Sensitivity\nLarge κ', transform=ax5.transAxes, 
            fontsize=9, color='darkblue', va='center')
    
    # # 6. Theoretical summary
    # ax6 = fig.add_subplot(2, 3, 6)
    # ax6.axis('off')
    # ax6.text(-0.15, 1.05, labels[5], transform=ax6.transAxes, fontsize=16, fontweight='bold', va='top')
    
    # # 使用实时参数生成说明
    # theory_text = f"""α-β Parameter Space Theoretical Summary:
    #    1. Parameter Definitions:
    #    • α = K$_D$ V N$_A$ / N  (Affinity parameter) = κ × β
    #    • β = Number of binding sites per bead (shown in plots)
    #    • κ = α/β  (Core identifiable parameter) = {kappa_fixed}
    #    2. α-β Degradation Phenomenon:
    #    • For fixed κ = {kappa_fixed}, different (α, β) combinations
    #      produce similar dose-response curves
    #    • Degradation condition: β > 10 (as shown in plot 5)
    #    • Boundary case: Special behavior at β=1 (left edge of plots)
    #    3. System Characteristics (from current analysis):
    #    • Current test concentration: μ = {mu_test}
    #    • Background noise level: b = {b}
    #    • Sensitivity ∝ 1/(κ+1) = {1/(kappa_fixed+1):.4f}
    #    • Dynamic range ∝ κ+1 = {kappa_fixed+1}
    #    • Sensitivity test at β = {beta_for_sensitivity}
    #    4. Fixed Probability Ranges [0,1]:
    #    • All probability axes fixed to [0,1]
    #    • p ∈ [0, 1] - Site occupancy probability (plots 1 & 3)
    #    • P_specific ∈ [0, 1] - Specific positive probability
    #    • P_pos ∈ [{b}, 1] - Total positive probability
    #    5. Plot Interpretation Guide:
    #    • Plot 1: p in log10(κ)-log10(β) space at μ={mu_test}
    #    • Plot 2: P$_{{pos}}$ in same parameter space
    #    • Plot 3: 3D view of p surface
    #    • Plot 4: Derived parameter log10(α) = log10(κ×β)
    #    • Plot 5: Sensitivity vs κ at β={beta_for_sensitivity}, μ={mu_low}
    #    6. Current Parameter Ranges:
    #    • κ range: {kappa_vals[0]:.2f} to {kappa_vals[-1]:.2f} ({len(kappa_vals)} points)
    #    • β range: {beta_vals[0]:.0f} to {beta_vals[-1]:.0f} ({len(beta_vals)} points)
       
    # """
    
    # ax6.text(0.1, 0.5, theory_text, fontsize=9,
    #         verticalalignment='center',
    #         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # plt.suptitle('Digital Immunoassay: α-β Parameter Space Comprehensive Analysis', 
    #              fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存为SVG
    if save_svg:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(output_dir, f"parameter_space_analysis_fixed_range_{timestamp}.svg")
        fig.savefig(filename, format='svg', bbox_inches='tight')
        print(f"Saved parameter space analysis plot as: {filename}")
    
    plt.show()
    
    return fig

# Main program
if __name__ == "__main__":
    print("Starting 3D visualization analysis of α-β degradation phenomenon...")
    print("="*70)
    print(f"Output directory for SVG files: {output_dir}")
    print("Key Color Bar Explanations:")
    print("1. P_pos: Total Positive Probability (0.01 to 1.0)")
    print("2. p: Site Occupancy Probability (0 to 1)")
    print("3. P_specific: Specific Positive Probability (0 to 1)")
    print("4. All probability axes FIXED to [0,1] range")
    print("="*70)
    
    # 1. Fixed κ values, plot 3D surfaces for multiple κ values
    print("\n1. Plotting 3D surfaces for different κ values...")
    kappa_values_to_plot = [1, 100, 1000]  # Different κ values
    beta_range_3d = (0.01, 10000, 100)      # β from 1 to 10000, 30 points
    mu_range_3d = (1e-3, 1e4, 100)          # μ from 0.001 to 10000, 30 points
    
    fig1 = plot_3d_surface_kappa_fixed(
        kappa_values=kappa_values_to_plot,
        beta_range=beta_range_3d,
        mu_range=mu_range_3d,
        b=0.1,
        save_svg=True
    )
    
    # 2. Fixed κ=10, detailed analysis
    print("\n2. Detailed analysis with fixed κ=10...")
    fig2 = plot_contour_and_projection(
        kappa_fixed=10,
        beta_range=(0.01, 10000, 100),
        mu_range=(1e-4, 1e4, 100),
        b=0.1,
        save_svg=True
    )
    
    # 3. Parameter space analysis
    print("\n3. Comprehensive parameter space analysis...")
    fig3 = plot_parameter_space_analysis(
        save_svg=True
    )
    
    print("\n" + "="*70)
    print("Analysis Complete!")
    print("="*70)
    print(f"\nSVG files saved in directory: {output_dir}")
    print("\nColor Bar Interpretations (All Fixed to [0,1] Range):")
    print("- Viridis/coolwarm/plasma colormaps: Value increases with brightness")
    print("- RdYlBu: Red = 1.0, Blue = 0.0")
    print("- Contour lines: Connect points with equal values")
    print("- 3D surfaces: Height represents value magnitude (0 to 1)")
    print("\nKey Physics Insights:")
    print("1. For fixed κ, when β>10, surface changes slowly in β direction → α-β degradation")
    print("2. Significant surface changes near β=1 → boundary case")
    print("3. Smaller κ → more sensitive system (surface rises faster)")
    print("4. Larger κ → wider dynamic range (surface more gradual)")
    print("5. All probability values properly normalized to [0,1] range")
    print("="*70)