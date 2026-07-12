"""
OptiCrop: Smart Agricultural Production Optimization Engine
Exploratory Data Analysis (EDA) Script
------------------------------------------------------------
This script performs exploratory data analysis on the crop recommendation dataset
and saves visualization plots inside static/images/eda/.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib
# Use 'Agg' non-interactive backend to prevent GUI popups and run headless
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Import our preprocessing functions
from data_preprocessing import load_dataset, validate_dataset

def main():
    print("=" * 60)
    print("OPTICROP: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    # 1. Define output directory and ensure it exists
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, 'static', 'images', 'eda')
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory for EDA plots: {output_dir}")

    # 2. Load and validate dataset
    try:
        df = load_dataset()
        val_results = validate_dataset(df)
        if not val_results['status']:
            print(f"Error: Dataset validation failed: {val_results['errors']}", file=sys.stderr)
            sys.exit(1)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        sys.exit(1)

    # Set Seaborn theme and styles
    sns.set_theme(style="whitegrid")
    # Custom agricultural theme colors
    primary_color = "#2E7D32"  # Forest green
    accent_color = "#F57F17"   # Warm gold/amber

    # =========================================================================
    # PLOT 1: Crop Class Distribution
    # =========================================================================
    print("Generating: crop_distribution.png...")
    plt.figure(figsize=(12, 6))
    crop_counts = df['label'].value_counts().sort_values(ascending=True)
    
    # Horizontal bar plot with custom color gradient
    colors = sns.color_palette("YlGnBu", len(crop_counts))
    crop_counts.plot(kind='barh', color=colors, edgecolor='gray', linewidth=0.5)
    
    plt.title('Distribution of Crop Classes in Dataset', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Number of Samples', fontsize=12, fontweight='bold')
    plt.ylabel('Crop Type', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'crop_distribution.png'), dpi=150)
    plt.close()

    # =========================================================================
    # PLOT 2: Feature Histograms (N, P, K, Temp, Humidity, pH, Rainfall)
    # =========================================================================
    print("Generating: feature_histograms.png...")
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    axes = axes.flatten()
    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    
    # Loop over features to create histograms with KDE
    for i, col in enumerate(features):
        sns.histplot(df[col], kde=True, ax=axes[i], color=primary_color, bins=30, stat="density", alpha=0.6)
        axes[i].set_title(f'Distribution of {col}', fontsize=13, fontweight='bold')
        axes[i].set_xlabel(col, fontsize=11)
        axes[i].set_ylabel('Density', fontsize=11)
        
    # Hide the 8th unused subplot axis
    axes[7].set_visible(False)
    
    plt.suptitle('Histograms and KDE Plots for Soil & Environmental Features', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'feature_histograms.png'), dpi=150)
    plt.close()

    # =========================================================================
    # PLOT 3: Correlation Matrix Heatmap
    # =========================================================================
    print("Generating: correlation_heatmap.png...")
    plt.figure(figsize=(10, 8))
    
    # Calculate correlation for numeric features only
    numeric_df = df[features]
    corr_matrix = numeric_df.corr()
    
    # Set up mask for upper triangle to improve readability
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Draw heatmap
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='BrBG', fmt='.2f', 
                vmin=-1, vmax=1, center=0, square=True, linewidths=0.5, 
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 11, "weight": "bold"})
    
    plt.title('Correlation Matrix Heatmap of Agricultural Features', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=150)
    plt.close()

    # =========================================================================
    # PLOT 4: Feature Boxplots (Outliers Inspection)
    # =========================================================================
    print("Generating: feature_boxplots.png...")
    fig, axes = plt.subplots(4, 2, figsize=(14, 18))
    axes = axes.flatten()
    
    # Loop over features to create boxplots
    for i, col in enumerate(features):
        sns.boxplot(y=df[col], ax=axes[i], color='#A5D6A7', width=0.5, flierprops={"markerfacecolor": "red", "markersize": 5})
        axes[i].set_title(f'Boxplot for {col} (Outliers Check)', fontsize=13, fontweight='bold')
        axes[i].set_ylabel(col, fontsize=11)
        
    axes[7].set_visible(False)
    
    plt.suptitle('Boxplots for Inspecting Feature Ranges & Outliers', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'feature_boxplots.png'), dpi=150)
    plt.close()

    # Calculate means grouped by crop
    grouped_df = df.groupby('label')[features].mean().reset_index()

    # =========================================================================
    # PLOT 5: Average NPK Requirements by Crop
    # =========================================================================
    print("Generating: average_npk_by_crop.png...")
    plt.figure(figsize=(16, 8))
    
    # Melt the data for Seaborn grouped bar plot
    npk_melted = pd.melt(grouped_df, id_vars=['label'], value_vars=['N', 'P', 'K'], 
                         var_name='Nutrient', value_name='Average Value')
    
    # Use a custom color palette for N, P, K
    npk_colors = {'N': '#1B5E20', 'P': '#E65100', 'K': '#0D47A1'}
    
    sns.barplot(data=npk_melted, x='label', y='Average Value', hue='Nutrient', palette=npk_colors)
    
    plt.title('Average Soil Nutrient (N, P, K) Requirements by Crop Class', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Crop Type', fontsize=12, fontweight='bold')
    plt.ylabel('Average Nutrient Level (mg/kg)', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Nutrients', fontsize=11, title_fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'average_npk_by_crop.png'), dpi=150)
    plt.close()

    # =========================================================================
    # PLOT 6: Average Temperature and Humidity by Crop
    # =========================================================================
    print("Generating: average_temperature_humidity_by_crop.png...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    
    # Temperature plot
    sns.barplot(data=grouped_df.sort_values('temperature'), x='label', y='temperature', ax=ax1, color='#D84315')
    ax1.set_title('Average Temperature Requirement by Crop', fontsize=14, fontweight='bold')
    ax1.set_xlabel('')
    ax1.set_ylabel('Temperature (°C)', fontsize=11, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    
    # Humidity plot
    sns.barplot(data=grouped_df.sort_values('humidity'), x='label', y='humidity', ax=ax2, color='#0277BD')
    ax2.set_title('Average Humidity Requirement by Crop', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Crop Type', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Humidity (%)', fontsize=11, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.suptitle('Average Temperature and Humidity Requirements by Crop Class', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'average_temperature_humidity_by_crop.png'), dpi=150)
    plt.close()

    # =========================================================================
    # PLOT 7: Average pH and Rainfall by Crop
    # =========================================================================
    print("Generating: average_ph_rainfall_by_crop.png...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
    
    # pH Level plot
    sns.barplot(data=grouped_df.sort_values('ph'), x='label', y='ph', ax=ax1, color='#6A1B9A')
    ax1.axhline(7.0, color='red', linestyle='--', alpha=0.5, label='Neutral pH (7.0)')
    ax1.set_title('Average Soil pH Level Requirement by Crop', fontsize=14, fontweight='bold')
    ax1.set_xlabel('')
    ax1.set_ylabel('pH Level', fontsize=11, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.legend()
    
    # Rainfall plot
    sns.barplot(data=grouped_df.sort_values('rainfall'), x='label', y='rainfall', ax=ax2, color='#1565C0')
    ax2.set_title('Average Rainfall Requirement by Crop', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Crop Type', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Rainfall (mm)', fontsize=11, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    
    plt.suptitle('Average Soil pH and Rainfall Requirements by Crop Class', fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(output_dir, 'average_ph_rainfall_by_crop.png'), dpi=150)
    plt.close()

    print("\nStatus: All EDA visualization plots successfully generated and saved!")
    print("=" * 60)

if __name__ == '__main__':
    main()
