#!/usr/bin/env python3
"""
Safetensor Comparison Tool

Compare two safetensor files to analyze differences between MLX outputs.
Useful for comparing DINO outputs from different runs or implementations.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import argparse
from datetime import datetime
import json

try:
    from safetensors import safe_open
except ImportError as e:
    print(f"Required dependencies missing: {e}")
    print("Please install: pip install safetensors matplotlib seaborn numpy")
    sys.exit(1)

class SafetensorComparator:
    """Compare two safetensor files and analyze their differences"""

    def __init__(self):
        pass

    def load_safetensor(self, safetensor_path: str) -> Dict:
        """Load tensor data and metadata from safetensor file"""
        print(f"🔄 Loading safetensor: {safetensor_path}")

        if not os.path.exists(safetensor_path):
            raise FileNotFoundError(f"Safetensor file not found: {safetensor_path}")

        with safe_open(safetensor_path, framework="numpy") as f:
            # Get tensor data
            tensor_names = list(f.keys())
            print(f"📦 Found tensors: {tensor_names}")

            # Load the main tensor (should be 'dino_features' or first available)
            if 'dino_features' in tensor_names:
                tensor_data = f.get_tensor('dino_features')
                tensor_name = 'dino_features'
            else:
                tensor_name = tensor_names[0]
                tensor_data = f.get_tensor(tensor_name)
                print(f"⚠️  Using tensor '{tensor_name}' (dino_features not found)")

            # Get metadata
            metadata = f.metadata() or {}

            # Calculate statistics
            stats = {
                'mean': float(np.mean(tensor_data)),
                'std': float(np.std(tensor_data)),
                'min': float(np.min(tensor_data)),
                'max': float(np.max(tensor_data)),
                'median': float(np.median(tensor_data)),
                'var': float(np.var(tensor_data))
            }

            return {
                'file_path': safetensor_path,
                'tensor_name': tensor_name,
                'shape': list(tensor_data.shape),
                'data': tensor_data,
                'stats': stats,
                'metadata': metadata,
                'dtype': str(tensor_data.dtype),
                'total_elements': tensor_data.size,
                'memory_size': tensor_data.nbytes
            }

    def compare_safetensors(self, safetensor1_path: str, safetensor2_path: str) -> Dict:
        """Compare two safetensor files"""
        print("🔄 Comparing safetensor files...")

        # Load both files
        data1 = self.load_safetensor(safetensor1_path)
        data2 = self.load_safetensor(safetensor2_path)

        # Extract arrays for comparison
        array1 = data1['data']
        array2 = data2['data']

        # Shape comparison
        shape1 = data1['shape']
        shape2 = data2['shape']
        shape_match = shape1 == shape2

        print(f"📊 Shape comparison:")
        print(f"  File 1: {shape1}")
        print(f"  File 2: {shape2}")
        print(f"  Match:  {shape_match}")

        # If shapes don't match, try to find comparable dimensions
        if not shape_match:
            print("⚠️  Shapes don't match - attempting element-wise comparison")

        # Flatten arrays for statistical comparison
        array1_flat = array1.flatten()
        array2_flat = array2.flatten()

        # Ensure same size for comparison
        min_size = min(len(array1_flat), len(array2_flat))
        array1_flat = array1_flat[:min_size]
        array2_flat = array2_flat[:min_size]

        # Calculate differences
        diff = array2_flat - array1_flat
        abs_diff = np.abs(diff)
        rel_diff = np.abs(diff) / (np.abs(array1_flat) + 1e-8)  # Avoid division by zero

        # Statistical comparison
        comparison_stats = {
            'shape_match': shape_match,
            'size_comparison': {
                'file1_size': len(array1.flatten()),
                'file2_size': len(array2.flatten()),
                'compared_size': min_size
            },
            'differences': {
                'mean_difference': float(np.mean(diff)),
                'std_difference': float(np.std(diff)),
                'max_difference': float(np.max(abs_diff)),
                'min_difference': float(np.min(abs_diff)),
                'mean_abs_difference': float(np.mean(abs_diff)),
                'median_abs_difference': float(np.median(abs_diff))
            },
            'correlations': {
                'pearson_correlation': float(np.corrcoef(array1_flat, array2_flat)[0, 1]),
                'cosine_similarity': float(np.dot(array1_flat, array2_flat) /
                                         (np.linalg.norm(array1_flat) * np.linalg.norm(array2_flat)))
            },
            'relative_metrics': {
                'rmse': float(np.sqrt(np.mean(diff**2))),
                'relative_error': float(np.sqrt(np.mean(diff**2)) / (np.abs(np.mean(array1_flat)) + 1e-8)),
                'max_relative_error': float(np.max(rel_diff)),
                'mean_relative_error': float(np.mean(rel_diff))
            },
            'value_ranges': {
                'file1_range': [float(np.min(array1_flat)), float(np.max(array1_flat))],
                'file2_range': [float(np.min(array2_flat)), float(np.max(array2_flat))],
                'difference_range': [float(np.min(diff)), float(np.max(diff))]
            },
            'percentile_analysis': {
                'diff_p95': float(np.percentile(abs_diff, 95)),
                'diff_p99': float(np.percentile(abs_diff, 99)),
                'rel_diff_p95': float(np.percentile(rel_diff, 95)),
                'rel_diff_p99': float(np.percentile(rel_diff, 99))
            }
        }

        return {
            'file1_info': data1,
            'file2_info': data2,
            'comparison_summary': comparison_stats,
            'arrays': {
                'file1_sample': array1_flat[:20].tolist(),
                'file2_sample': array2_flat[:20].tolist(),
                'difference_sample': diff[:20].tolist()
            }
        }

    def visualize_comparison(self, comparison: Dict, save_path: Optional[str] = None):
        """Create detailed visualization of the comparison"""
        print("🔄 Creating comparison visualization...")

        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Safetensor Files Comparison', fontsize=16)

        # Get arrays
        array1 = comparison['file1_info']['data'].flatten()
        array2 = comparison['file2_info']['data'].flatten()
        min_size = min(len(array1), len(array2))
        array1 = array1[:min_size]
        array2 = array2[:min_size]
        diff = array2 - array1

        # 1. File 1 histogram
        axes[0, 0].hist(array1, bins=50, alpha=0.7, color='blue', density=True)
        axes[0, 0].set_title(f'File 1 Distribution\n{Path(comparison["file1_info"]["file_path"]).name}')
        axes[0, 0].set_xlabel('Value')
        axes[0, 0].set_ylabel('Density')

        # 2. File 2 histogram
        axes[0, 1].hist(array2, bins=50, alpha=0.7, color='red', density=True)
        axes[0, 1].set_title(f'File 2 Distribution\n{Path(comparison["file2_info"]["file_path"]).name}')
        axes[0, 1].set_xlabel('Value')
        axes[0, 1].set_ylabel('Density')

        # 3. Overlaid histograms
        axes[0, 2].hist(array1, bins=50, alpha=0.5, color='blue', density=True, label='File 1')
        axes[0, 2].hist(array2, bins=50, alpha=0.5, color='red', density=True, label='File 2')
        axes[0, 2].set_title('Overlaid Distributions')
        axes[0, 2].set_xlabel('Value')
        axes[0, 2].set_ylabel('Density')
        axes[0, 2].legend()

        # 4. Scatter plot comparison
        sample_size = min(2000, len(array1))
        indices = np.random.choice(len(array1), sample_size, replace=False)
        axes[1, 0].scatter(array1[indices], array2[indices], alpha=0.5, s=1)
        axes[1, 0].plot([array1.min(), array1.max()], [array1.min(), array1.max()], 'r--', linewidth=2)
        axes[1, 0].set_title('File 1 vs File 2 Scatter')
        axes[1, 0].set_xlabel('File 1 Values')
        axes[1, 0].set_ylabel('File 2 Values')

        # 5. Difference histogram
        axes[1, 1].hist(diff, bins=50, alpha=0.7, color='green', density=True)
        axes[1, 1].set_title('Difference Distribution (File 2 - File 1)')
        axes[1, 1].set_xlabel('Difference')
        axes[1, 1].set_ylabel('Density')

        # 6. Absolute difference histogram (log scale)
        abs_diff = np.abs(diff)
        axes[1, 2].hist(abs_diff[abs_diff > 0], bins=50, alpha=0.7, color='orange', density=True)
        axes[1, 2].set_title('Absolute Difference Distribution')
        axes[1, 2].set_xlabel('|Difference|')
        axes[1, 2].set_ylabel('Density')
        axes[1, 2].set_yscale('log')

        # 7. Difference over index
        sample_indices = np.linspace(0, len(diff)-1, min(2000, len(diff)), dtype=int)
        axes[2, 0].plot(sample_indices, diff[sample_indices], 'g-', linewidth=0.5, alpha=0.7)
        axes[2, 0].set_title('Difference Over Index')
        axes[2, 0].set_xlabel('Index')
        axes[2, 0].set_ylabel('Difference')

        # 8. Relative error plot
        rel_error = np.abs(diff) / (np.abs(array1) + 1e-8)
        axes[2, 1].plot(sample_indices, rel_error[sample_indices], 'purple', linewidth=0.5, alpha=0.7)
        axes[2, 1].set_title('Relative Error Over Index')
        axes[2, 1].set_xlabel('Index')
        axes[2, 1].set_ylabel('Relative Error')
        axes[2, 1].set_yscale('log')

        # 9. Comparison statistics text
        stats = comparison['comparison_summary']
        stats_text = f"""Comparison Statistics:

Shape Match: {stats['shape_match']}
Correlation: {stats['correlations']['pearson_correlation']:.6f}
Cosine Similarity: {stats['correlations']['cosine_similarity']:.6f}

Mean Difference: {stats['differences']['mean_difference']:.6e}
Max Difference: {stats['differences']['max_difference']:.6e}
RMSE: {stats['relative_metrics']['rmse']:.6e}
Relative Error: {stats['relative_metrics']['relative_error']:.2%}

P95 Abs Diff: {stats['percentile_analysis']['diff_p95']:.6e}
P99 Abs Diff: {stats['percentile_analysis']['diff_p99']:.6e}
        """

        axes[2, 2].text(0.05, 0.95, stats_text, transform=axes[2, 2].transAxes,
                       fontsize=9, verticalalignment='top', fontfamily='monospace')
        axes[2, 2].set_xlim(0, 1)
        axes[2, 2].set_ylim(0, 1)
        axes[2, 2].axis('off')
        axes[2, 2].set_title('Statistics Summary')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Visualization saved to: {save_path}")

        plt.show()

    def generate_comparison_report(self, comparison: Dict, output_path: str) -> Dict:
        """Generate detailed comparison report"""
        report = {
            'comparison_metadata': {
                'timestamp': datetime.now().isoformat(),
                'file1_path': comparison['file1_info']['file_path'],
                'file2_path': comparison['file2_info']['file_path'],
                'comparison_type': 'Safetensor_vs_Safetensor'
            },
            'file_info': {
                'file1': {
                    'shape': comparison['file1_info']['shape'],
                    'dtype': comparison['file1_info']['dtype'],
                    'total_elements': comparison['file1_info']['total_elements'],
                    'memory_size': comparison['file1_info']['memory_size'],
                    'metadata': comparison['file1_info']['metadata'],
                    'stats': comparison['file1_info']['stats']
                },
                'file2': {
                    'shape': comparison['file2_info']['shape'],
                    'dtype': comparison['file2_info']['dtype'],
                    'total_elements': comparison['file2_info']['total_elements'],
                    'memory_size': comparison['file2_info']['memory_size'],
                    'metadata': comparison['file2_info']['metadata'],
                    'stats': comparison['file2_info']['stats']
                }
            },
            'statistical_comparison': comparison['comparison_summary'],
            'sample_values': comparison['arrays'],
            'recommendations': self._generate_recommendations(comparison)
        }

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)

        print(f"📄 Detailed report saved to: {output_path}")
        return report

    def _generate_recommendations(self, comparison: Dict) -> List[str]:
        """Generate recommendations based on comparison results"""
        recommendations = []
        stats = comparison['comparison_summary']

        if not stats['shape_match']:
            recommendations.append("⚠️  Shape mismatch detected - check tensor dimensions")

        correlation = stats['correlations']['pearson_correlation']
        if correlation < 0.9:
            recommendations.append(f"⚠️  Low correlation ({correlation:.3f}) - significant differences detected")
        elif correlation > 0.999:
            recommendations.append(f"✅ Excellent correlation ({correlation:.3f}) - files are nearly identical")
        else:
            recommendations.append(f"✅ Good correlation ({correlation:.3f}) - files are similar")

        relative_error = stats['relative_metrics']['relative_error']
        if relative_error > 0.01:  # 1%
            recommendations.append(f"⚠️  High relative error ({relative_error:.2%}) - investigate differences")
        elif relative_error < 0.001:  # 0.1%
            recommendations.append(f"✅ Low relative error ({relative_error:.2%}) - files are very similar")

        max_diff = stats['differences']['max_difference']
        if max_diff > 0.1:
            recommendations.append(f"⚠️  Large maximum difference ({max_diff:.6f}) - check for outliers")

        # Check metadata differences
        meta1 = comparison['file1_info']['metadata']
        meta2 = comparison['file2_info']['metadata']

        if meta1.get('framework') != meta2.get('framework'):
            recommendations.append(f"ℹ️  Different frameworks: {meta1.get('framework')} vs {meta2.get('framework')}")

        if meta1.get('platform') != meta2.get('platform'):
            recommendations.append(f"ℹ️  Different platforms: {meta1.get('platform')} vs {meta2.get('platform')}")

        return recommendations

def main():
    parser = argparse.ArgumentParser(description="Compare two safetensor files")
    parser.add_argument("safetensor1", help="Path to first safetensor file")
    parser.add_argument("safetensor2", help="Path to second safetensor file")
    parser.add_argument("--output_dir", "-o", default="./safetensor_comparison_results",
                       help="Output directory for comparison results")
    parser.add_argument("--no_viz", action="store_true",
                       help="Skip visualization (useful for headless environments)")

    args = parser.parse_args()

    try:
        # Create output directory
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Initialize comparator
        comparator = SafetensorComparator()

        # Compare safetensor files
        comparison = comparator.compare_safetensors(args.safetensor1, args.safetensor2)

        # Generate visualization
        if not args.no_viz:
            viz_path = output_path / "safetensor_comparison_visualization.png"
            comparator.visualize_comparison(comparison, str(viz_path))

        # Generate report
        report_path = output_path / "safetensor_comparison_report.json"
        report = comparator.generate_comparison_report(comparison, str(report_path))

        # Print summary
        print(f"\n🎉 Comparison completed!")
        print(f"📁 Results saved in: {output_path}")
        print(f"\n📊 Summary:")
        print(f"  Shape Match: {comparison['comparison_summary']['shape_match']}")
        print(f"  Correlation: {comparison['comparison_summary']['correlations']['pearson_correlation']:.6f}")
        print(f"  RMSE: {comparison['comparison_summary']['relative_metrics']['rmse']:.6e}")
        print(f"  Relative Error: {comparison['comparison_summary']['relative_metrics']['relative_error']:.2%}")

        print(f"\n💡 Recommendations:")
        for rec in report['recommendations']:
            print(f"  {rec}")

    except Exception as e:
        print(f"❌ Comparison failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()