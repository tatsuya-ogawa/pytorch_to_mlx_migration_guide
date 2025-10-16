#!/usr/bin/env python3
"""
PyTorch-MLX Weight Mapping Analysis Tool

このスクリプトはPyTorchの重みをMLXに正確にマッピングするための
変換対応候補を分析し、形状変換やキー名変換のルールを生成します。
"""

import json
import argparse
import numpy as np
from typing import Dict, List, Set, Tuple, Any
from pathlib import Path
from collections import defaultdict
import sys

class WeightMappingAnalyzer:
    def __init__(self, pytorch_file: str, mlx_file: str):
        self.pytorch_data = self._load_json(pytorch_file)
        self.mlx_data = self._load_json(mlx_file)

    def _load_json(self, filepath: str) -> Dict:
        """JSONファイルを読み込み"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

    def extract_parameter_info(self) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
        """PyTorchとMLXからパラメータ情報を抽出"""
        pytorch_params = {}
        mlx_params = {}

        # PyTorch parameters extraction
        if 'pytorch_parameters' in self.pytorch_data:
            for param_name, param_info in self.pytorch_data['pytorch_parameters'].items():
                pytorch_params[param_name] = {
                    'shape': param_info['shape'],
                    'dtype': param_info['dtype'],
                    'size': param_info['size'],
                    'ndim': param_info['ndim']
                }

        # MLX parameters extraction
        if 'modules' in self.mlx_data:
            for module_name, module_data in self.mlx_data['modules'].items():
                if 'parameter_groups' in module_data:
                    for group_name, params in module_data['parameter_groups'].items():
                        for param in params:
                            if 'key' in param:
                                mlx_params[param['key']] = {
                                    'shape': param['shape'],
                                    'dtype': param['dtype'],
                                    'size': param['size'],
                                    'ndim': param['ndim']
                                }

        return pytorch_params, mlx_params

    def analyze_shape_transformations(self) -> Dict[str, Any]:
        """形状変換が必要なパラメータを分析"""
        pytorch_params, mlx_params = self.extract_parameter_info()

        # キー名マッピングを作成
        name_mapping = self.create_name_mapping(pytorch_params, mlx_params)

        shape_transformations = []
        compatible_params = []
        size_mismatches = []

        for pytorch_key, pytorch_info in pytorch_params.items():
            if pytorch_key in name_mapping:
                mlx_key = name_mapping[pytorch_key]
                mlx_info = mlx_params[mlx_key]

                pytorch_shape = pytorch_info['shape']
                mlx_shape = mlx_info['shape']
                pytorch_size = pytorch_info['size']
                mlx_size = mlx_info['size']

                # サイズが違う場合は重大な問題
                if pytorch_size != mlx_size:
                    size_mismatches.append({
                        'pytorch_key': pytorch_key,
                        'mlx_key': mlx_key,
                        'pytorch_shape': pytorch_shape,
                        'mlx_shape': mlx_shape,
                        'pytorch_size': pytorch_size,
                        'mlx_size': mlx_size
                    })
                    continue

                # 形状が違うが要素数が同じ場合は変換可能
                if pytorch_shape != mlx_shape:
                    transformation = self.identify_transformation_type(
                        pytorch_key, pytorch_shape, mlx_shape
                    )
                    shape_transformations.append({
                        'pytorch_key': pytorch_key,
                        'mlx_key': mlx_key,
                        'pytorch_shape': pytorch_shape,
                        'mlx_shape': mlx_shape,
                        'transformation': transformation,
                        'transpose_axes': self.calculate_transpose_axes(pytorch_shape, mlx_shape, transformation)
                    })
                else:
                    compatible_params.append({
                        'pytorch_key': pytorch_key,
                        'mlx_key': mlx_key,
                        'shape': pytorch_shape
                    })

        return {
            'shape_transformations': shape_transformations,
            'compatible_params': compatible_params,
            'size_mismatches': size_mismatches,
            'name_mapping': name_mapping
        }

    def identify_transformation_type(self, param_key: str, pytorch_shape: List[int], mlx_shape: List[int]) -> str:
        """パラメータキーと形状から変換タイプを特定"""

        # Conv2d weights
        if ('patch_embeddings.projection.weight' in param_key or
            'conv' in param_key.lower()) and len(pytorch_shape) == 4:
            return 'conv2d_weight'

        # ConvTransposed2d weights
        if ('upsample.weight' in param_key or
            'convtranspose' in param_key.lower() or
            'deconv' in param_key.lower()) and len(pytorch_shape) == 4:
            return 'convtransposed2d_weight'

        # Linear weights
        if 'weight' in param_key and len(pytorch_shape) == 2:
            if pytorch_shape == mlx_shape[::-1]:  # Transposed
                return 'linear_weight_transposed'
            else:
                return 'linear_weight'

        # Embedding weights
        if 'embeddings' in param_key and len(pytorch_shape) >= 2:
            if len(pytorch_shape) == 4 and len(mlx_shape) == 4:
                return 'embedding_4d'
            elif len(pytorch_shape) == 2:
                return 'embedding_2d'

        # その他
        return 'unknown'

    def calculate_transpose_axes(self, pytorch_shape: List[int], mlx_shape: List[int], transformation: str) -> List[int]:
        """必要な転置軸を計算"""

        if transformation == 'conv2d_weight':
            # PyTorch [out, in, h, w] -> MLX [out, h, w, in]
            return [0, 2, 3, 1]

        elif transformation == 'convtransposed2d_weight':
            # PyTorch [in, out, h, w] -> MLX [out, h, w, in]
            return [1, 2, 3, 0]

        elif transformation == 'linear_weight_transposed':
            # PyTorch [out, in] -> MLX [in, out]
            return [1, 0]

        elif transformation == 'embedding_4d':
            # 4次元embeddingの場合、具体的な変換を分析
            return self._analyze_4d_permutation(pytorch_shape, mlx_shape)

        else:
            # 一般的な場合、総当たりで最適な転置を見つける
            return self._find_best_transpose(pytorch_shape, mlx_shape)

    def _analyze_4d_permutation(self, pytorch_shape: List[int], mlx_shape: List[int]) -> List[int]:
        """4次元テンソルの順列を分析"""
        # 各次元のサイズをマッピング
        for perm in [[0,1,2,3], [0,1,3,2], [0,2,1,3], [0,2,3,1], [0,3,1,2], [0,3,2,1],
                     [1,0,2,3], [1,0,3,2], [1,2,0,3], [1,2,3,0], [1,3,0,2], [1,3,2,0],
                     [2,0,1,3], [2,0,3,1], [2,1,0,3], [2,1,3,0], [2,3,0,1], [2,3,1,0],
                     [3,0,1,2], [3,0,2,1], [3,1,0,2], [3,1,2,0], [3,2,0,1], [3,2,1,0]]:
            transformed = [pytorch_shape[i] for i in perm]
            if transformed == mlx_shape:
                return perm
        return [0, 1, 2, 3]  # デフォルト（変換なし）

    def _find_best_transpose(self, pytorch_shape: List[int], mlx_shape: List[int]) -> List[int]:
        """最適な転置を見つける"""
        if len(pytorch_shape) != len(mlx_shape):
            return list(range(len(pytorch_shape)))

        # 2次元の場合
        if len(pytorch_shape) == 2:
            if pytorch_shape == mlx_shape[::-1]:
                return [1, 0]
            return [0, 1]

        # 3次元以上は総当たり（簡易版）
        import itertools
        for perm in itertools.permutations(range(len(pytorch_shape))):
            transformed = [pytorch_shape[i] for i in perm]
            if transformed == mlx_shape:
                return list(perm)

        return list(range(len(pytorch_shape)))

    def create_name_mapping(self, pytorch_params: Dict, mlx_params: Dict) -> Dict[str, str]:
        """PyTorchキー -> MLXキーのマッピングを作成"""
        mapping = {}

        pytorch_keys = set(pytorch_params.keys())
        mlx_keys = set(mlx_params.keys())

        for pytorch_key in pytorch_keys:
            # 直接マッチを試行
            if pytorch_key in mlx_keys:
                mapping[pytorch_key] = pytorch_key
                continue

            # 名前変換を適用
            mlx_key = self.transform_key_name(pytorch_key)
            if mlx_key in mlx_keys:
                mapping[pytorch_key] = mlx_key
                continue

            # 部分マッチを試行
            best_match = self.find_best_key_match(pytorch_key, mlx_keys, pytorch_params, mlx_params)
            if best_match:
                mapping[pytorch_key] = best_match

        return mapping

    def transform_key_name(self, pytorch_key: str) -> str:
        """PyTorchキー名をMLXキー名に変換"""
        mlx_key = pytorch_key

        # コンポーネント名変換
        mlx_key = mlx_key.replace('image_tokenizer', 'imageTokenizer')
        mlx_key = mlx_key.replace('backbone', 'transformer_backbone')
        mlx_key = mlx_key.replace('post_processor', 'postProcessor')
        mlx_key = mlx_key.replace('decoder', 'nerf_decoder')

        # LayerNorm変換
        mlx_key = mlx_key.replace('.layernorm_after', '.attention.output.LayerNorm')
        mlx_key = mlx_key.replace('.layernorm_before', '.output.LayerNorm')

        # Tokenizer変換
        if 'tokenizer.embeddings' in pytorch_key:
            mlx_key = mlx_key.replace('tokenizer.embeddings', 'triplane_tokenizer.embeddings.weight')

        return mlx_key

    def find_best_key_match(self, pytorch_key: str, mlx_keys: Set[str], pytorch_params: Dict, mlx_params: Dict) -> str:
        """形状とサイズを考慮してベストマッチを見つける"""
        pytorch_info = pytorch_params[pytorch_key]
        pytorch_size = pytorch_info['size']

        candidates = []
        for mlx_key in mlx_keys:
            mlx_info = mlx_params[mlx_key]
            if mlx_info['size'] == pytorch_size:
                # キー名の類似度を計算
                similarity = self.calculate_key_similarity(pytorch_key, mlx_key)
                candidates.append((mlx_key, similarity))

        if candidates:
            # 最も類似度の高いキーを返す
            return max(candidates, key=lambda x: x[1])[0]

        return None

    def calculate_key_similarity(self, key1: str, key2: str) -> float:
        """キー名の類似度を計算（簡易版）"""
        words1 = set(key1.replace('.', ' ').replace('_', ' ').split())
        words2 = set(key2.replace('.', ' ').replace('_', ' ').split())

        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))

        return intersection / union if union > 0 else 0.0

    def generate_conversion_code(self, analysis_result: Dict) -> str:
        """変換コードを生成"""
        code_lines = []
        code_lines.append("def convert_pytorch_to_mlx_weights(pytorch_weights: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:")
        code_lines.append('    """PyTorch重みをMLX形式に変換"""')
        code_lines.append("    mlx_weights = {}")
        code_lines.append("")

        # 名前マッピング
        code_lines.append("    # キー名マッピング")
        name_mapping = analysis_result['name_mapping']
        for pytorch_key, mlx_key in name_mapping.items():
            if pytorch_key != mlx_key:
                code_lines.append(f"    # {pytorch_key} -> {mlx_key}")

        code_lines.append("")

        # 形状変換
        code_lines.append("    # 形状変換")
        for transform in analysis_result['shape_transformations']:
            pytorch_key = transform['pytorch_key']
            mlx_key = transform['mlx_key']
            transformation = transform['transformation']
            transpose_axes = transform['transpose_axes']

            code_lines.append(f"    # {transformation}: {pytorch_key}")
            code_lines.append(f"    if '{pytorch_key}' in pytorch_weights:")
            code_lines.append(f"        weight = pytorch_weights['{pytorch_key}'].detach().cpu().numpy()")
            code_lines.append(f"        mlx_weights['{mlx_key}'] = weight.transpose({transpose_axes})")
            code_lines.append("")

        # 互換パラメータ
        code_lines.append("    # 互換パラメータ（形状変換不要）")
        for param in analysis_result['compatible_params']:
            pytorch_key = param['pytorch_key']
            mlx_key = param['mlx_key']
            if pytorch_key == mlx_key:
                code_lines.append(f"    if '{pytorch_key}' in pytorch_weights:")
                code_lines.append(f"        mlx_weights['{mlx_key}'] = pytorch_weights['{pytorch_key}'].detach().cpu().numpy()")
            else:
                code_lines.append(f"    if '{pytorch_key}' in pytorch_weights:")
                code_lines.append(f"        mlx_weights['{mlx_key}'] = pytorch_weights['{pytorch_key}'].detach().cpu().numpy()")

        code_lines.append("")
        code_lines.append("    return mlx_weights")

        return "\n".join(code_lines)

    def generate_analysis_report(self) -> str:
        """完全な分析レポートを生成"""
        analysis_result = self.analyze_shape_transformations()

        report = []
        report.append("=" * 60)
        report.append("PyTorch-MLX Weight Mapping Analysis Report")
        report.append("=" * 60)
        report.append("")

        # サマリー
        report.append("📊 SUMMARY")
        report.append(f"Shape Transformations Required: {len(analysis_result['shape_transformations'])}")
        report.append(f"Compatible Parameters: {len(analysis_result['compatible_params'])}")
        report.append(f"Size Mismatches: {len(analysis_result['size_mismatches'])}")
        report.append(f"Total Mapped Parameters: {len(analysis_result['name_mapping'])}")
        report.append("")

        # 形状変換が必要なパラメータ
        if analysis_result['shape_transformations']:
            report.append("🔄 SHAPE TRANSFORMATIONS REQUIRED")
            report.append("")
            for transform in analysis_result['shape_transformations']:
                report.append(f"Parameter: {transform['pytorch_key']}")
                report.append(f"  PyTorch Shape: {transform['pytorch_shape']}")
                report.append(f"  MLX Shape: {transform['mlx_shape']}")
                report.append(f"  Transformation: {transform['transformation']}")
                report.append(f"  Transpose Axes: {transform['transpose_axes']}")
                report.append(f"  MLX Key: {transform['mlx_key']}")
                report.append("")

        # サイズミスマッチ
        if analysis_result['size_mismatches']:
            report.append("❌ SIZE MISMATCHES (CRITICAL)")
            report.append("")
            for mismatch in analysis_result['size_mismatches']:
                report.append(f"Parameter: {mismatch['pytorch_key']}")
                report.append(f"  PyTorch: {mismatch['pytorch_shape']} (size: {mismatch['pytorch_size']})")
                report.append(f"  MLX: {mismatch['mlx_shape']} (size: {mismatch['mlx_size']})")
                report.append(f"  MLX Key: {mismatch['mlx_key']}")
                report.append("")

        # 変換コード
        report.append("💻 GENERATED CONVERSION CODE")
        report.append("")
        report.append("```python")
        report.append(self.generate_conversion_code(analysis_result))
        report.append("```")

        return "\n".join(report)

def main():
    parser = argparse.ArgumentParser(description='Analyze PyTorch-MLX weight mapping requirements')
    parser.add_argument('--pytorch', required=True, help='Path to PyTorch analysis JSON')
    parser.add_argument('--mlx', required=True, help='Path to MLX analysis JSON')
    parser.add_argument('--output', help='Output file for analysis report')
    parser.add_argument('--generate-code', action='store_true', help='Generate conversion code only')

    args = parser.parse_args()

    # Check if files exist
    if not Path(args.pytorch).exists():
        print(f"❌ PyTorch file not found: {args.pytorch}")
        sys.exit(1)

    if not Path(args.mlx).exists():
        print(f"❌ MLX file not found: {args.mlx}")
        sys.exit(1)

    # Run analysis
    analyzer = WeightMappingAnalyzer(args.pytorch, args.mlx)

    if args.generate_code:
        # Generate only conversion code
        analysis_result = analyzer.analyze_shape_transformations()
        code = analyzer.generate_conversion_code(analysis_result)
        print(code)
    else:
        # Generate full report
        report = analyzer.generate_analysis_report()

        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"✅ Analysis report saved to {args.output}")
        else:
            print(report)

if __name__ == "__main__":
    main()