#!/usr/bin/env python3
"""
MLX-PyTorch Structure Comparison Tool

効率的にMLXとPyTorchの構造差分を検証するスクリプト
"""

import json
import argparse
from typing import Dict, List, Set, Tuple, Any
from pathlib import Path
from collections import defaultdict
import sys

class StructureComparator:
    def __init__(self, pytorch_file: str, mlx_file: str):
        self.pytorch_data = self._load_json(pytorch_file)
        self.mlx_data = self._load_json(mlx_file)

    def _load_json(self, filepath: str) -> Dict:
        """JSONファイルを読み込み"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

    def extract_parameter_keys(self) -> Tuple[Set[str], Set[str]]:
        """PyTorchとMLXからパラメータキーを抽出"""
        pytorch_keys = set()
        mlx_keys = set()

        # PyTorch keys extraction
        if 'pytorch_parameters' in self.pytorch_data:
            for param_name in self.pytorch_data['pytorch_parameters'].keys():
                pytorch_keys.add(param_name)
        elif 'parameters' in self.pytorch_data:
            for param in self.pytorch_data['parameters']:
                if 'name' in param:
                    pytorch_keys.add(param['name'])

        # MLX keys extraction - handle nested module structure
        try:
            if 'modules' in self.mlx_data and isinstance(self.mlx_data['modules'], dict):
                mlx_keys.update(self._extract_mlx_keys_recursive(self.mlx_data['modules'], prefix=""))
            elif 'parameter_groups' in self.mlx_data and isinstance(self.mlx_data['parameter_groups'], dict):
                # Direct parameter groups (fallback)
                for group_name, params in self.mlx_data['parameter_groups'].items():
                    if isinstance(params, list):
                        for param in params:
                            if isinstance(param, dict) and 'key' in param:
                                mlx_keys.add(param['key'])
        except Exception as e:
            print(f"Warning: Error extracting MLX keys: {e}")
            print(f"MLX data structure: {type(self.mlx_data)}")
            if isinstance(self.mlx_data, dict):
                print(f"MLX data keys: {list(self.mlx_data.keys())}")
                # Try to debug the structure
                for key, value in self.mlx_data.items():
                    print(f"  {key}: {type(value)}")
                    if isinstance(value, dict) and len(value) < 10:
                        print(f"    {list(value.keys())}")
            # Continue with empty set if extraction fails
            pass

        return pytorch_keys, mlx_keys

    def _extract_mlx_keys_recursive(self, modules_data: Dict, prefix: str = "") -> Set[str]:
        """MLXのネストしたモジュール構造から再帰的にキーを抽出"""
        keys = set()

        if not isinstance(modules_data, dict):
            return keys

        for module_name, module_data in modules_data.items():
            if not isinstance(module_data, dict):
                continue

            current_prefix = f"{prefix}.{module_name}" if prefix else module_name

            # parameter_groupsがある場合
            if 'parameter_groups' in module_data and isinstance(module_data['parameter_groups'], dict):
                for group_name, params in module_data['parameter_groups'].items():
                    if isinstance(params, list):
                        for param in params:
                            if isinstance(param, dict) and 'key' in param:
                                # NeRFRenderer等のプレフィックスを除去してフラットなキーにする
                                param_key = param['key']
                                if param_key.startswith('nerf_renderer.') or param_key.startswith('renderer.'):
                                    # レンダラー以外のコンポーネントキーを抽出
                                    parts = param_key.split('.')
                                    if len(parts) > 1:
                                        # nerf_renderer.image_tokenizer.* -> image_tokenizer.*
                                        clean_key = '.'.join(parts[1:])
                                        keys.add(clean_key)
                                    else:
                                        keys.add(param_key)
                                else:
                                    keys.add(param_key)

            # ネストしたmodulesがある場合は再帰的に処理
            if 'modules' in module_data and isinstance(module_data['modules'], dict):
                keys.update(self._extract_mlx_keys_recursive(module_data['modules'], current_prefix))

        return keys

    def analyze_component_mapping(self) -> Dict[str, Dict]:
        """コンポーネント別のマッピング分析"""
        pytorch_keys, mlx_keys = self.extract_parameter_keys()

        # コンポーネント別に分類
        pytorch_components = defaultdict(list)
        mlx_components = defaultdict(list)

        for key in pytorch_keys:
            component = self._classify_component(key, is_pytorch=True)
            pytorch_components[component].append(key)

        for key in mlx_keys:
            component = self._classify_component(key, is_pytorch=False)
            mlx_components[component].append(key)

        return {
            'pytorch': dict(pytorch_components),
            'mlx': dict(mlx_components)
        }

    def _classify_component(self, key: str, is_pytorch: bool) -> str:
        """パラメータキーからコンポーネントを分類"""
        # キーを正規化（NeRFRendererプレフィックスを除去）
        normalized_key = key
        if key.startswith('nerf_renderer.') or key.startswith('renderer.'):
            parts = key.split('.')
            if len(parts) > 1:
                normalized_key = '.'.join(parts[1:])

        # Check order matters - more specific patterns first

        # Image Tokenizer classification
        if 'image_tokenizer' in normalized_key:
            return 'image_tokenizer'
        elif 'imageTokenizer' in normalized_key:
            return 'image_tokenizer'
        elif 'model.encoder' in normalized_key:  # MLX ViT structure
            return 'image_tokenizer'

        # Decoder classification
        elif 'decoder.layers' in normalized_key:
            return 'decoder'
        elif normalized_key.startswith('nerf_decoder.') or (normalized_key.startswith('layers.') and not is_pytorch):
            return 'decoder'
        elif normalized_key.startswith('decoder.'):
            return 'decoder'

        # Backbone classification
        elif 'backbone' in normalized_key:
            return 'backbone'
        elif normalized_key.startswith('transformer_backbone.') or 'transformer_blocks' in normalized_key:
            return 'backbone'

        # Post Processor classification
        elif 'post_processor' in normalized_key:
            return 'post_processor'
        elif normalized_key.startswith('postProcessor.'):
            return 'post_processor'

        # Triplane Tokenizer classification
        elif ('tokenizer' in normalized_key and 'image' not in normalized_key) or 'triplane_tokenizer' in normalized_key:
            return 'triplane_tokenizer'

        # Renderer classification (only for actual renderer components)
        elif 'renderer' in normalized_key and not any(comp in normalized_key for comp in ['image_tokenizer', 'backbone', 'decoder', 'post_processor', 'tokenizer']):
            return 'renderer'

        else:
            return 'other'

    def compare_decoder_mapping(self) -> Dict[str, Any]:
        """NeRF Decoderの詳細マッピング比較"""
        pytorch_keys, mlx_keys = self.extract_parameter_keys()

        # Decoder keys only
        pytorch_decoder = [k for k in pytorch_keys if 'decoder.layers' in k]
        mlx_decoder = [k for k in mlx_keys if k.startswith('nerf_decoder.') or k.startswith('layers.')]

        # Sort for comparison
        pytorch_decoder.sort()
        mlx_decoder.sort()

        # Extract layer indices
        pytorch_indices = set()
        mlx_indices = set()

        for key in pytorch_decoder:
            parts = key.split('.')
            if len(parts) >= 3 and parts[1] == 'layers':
                pytorch_indices.add(int(parts[2]))

        for key in mlx_decoder:
            parts = key.split('.')
            if key.startswith('nerf_decoder.layers.') and len(parts) >= 4:
                mlx_indices.add(int(parts[2]))
            elif key.startswith('layers.') and len(parts) >= 2:
                mlx_indices.add(int(parts[1]))

        return {
            'pytorch_keys': pytorch_decoder,
            'mlx_keys': mlx_decoder,
            'pytorch_indices': sorted(pytorch_indices),
            'mlx_indices': sorted(mlx_indices),
            'indices_match': pytorch_indices == mlx_indices,
            'key_count_pytorch': len(pytorch_decoder),
            'key_count_mlx': len(mlx_decoder)
        }

    def compare_image_tokenizer(self) -> Dict[str, Any]:
        """Image Tokenizerの詳細比較"""
        pytorch_keys, mlx_keys = self.extract_parameter_keys()

        pytorch_vit = [k for k in pytorch_keys if 'image_tokenizer' in k]
        # Use same classification logic as component breakdown
        mlx_vit = [k for k in mlx_keys if self._classify_component(k, is_pytorch=False) == 'image_tokenizer']

        return {
            'pytorch_keys': len(pytorch_vit),
            'mlx_keys': len(mlx_vit),
            'pytorch_sample': pytorch_vit[:5],
            'mlx_sample': mlx_vit[:5],
            'key_count_match': len(pytorch_vit) == len(mlx_vit)
        }

    def generate_mapping_report(self) -> str:
        """完全なマッピングレポートを生成"""
        pytorch_keys, mlx_keys = self.extract_parameter_keys()
        components = self.analyze_component_mapping()
        decoder_analysis = self.compare_decoder_mapping()
        vit_analysis = self.compare_image_tokenizer()

        report = []
        report.append("=" * 60)
        report.append("MLX-PyTorch Structure Comparison Report")
        report.append("=" * 60)
        report.append("")

        # Summary
        report.append("📊 SUMMARY")
        report.append(f"PyTorch total parameters: {len(pytorch_keys)}")
        report.append(f"MLX total parameters: {len(mlx_keys)}")
        report.append(f"Difference: {len(pytorch_keys) - len(mlx_keys)}")
        report.append("")

        # Component breakdown
        report.append("🔧 COMPONENT BREAKDOWN")
        report.append("")
        for component in ['image_tokenizer', 'decoder', 'backbone', 'post_processor', 'triplane_tokenizer', 'renderer', 'other']:
            pytorch_count = len(components['pytorch'].get(component, []))
            mlx_count = len(components['mlx'].get(component, []))
            status = "✅" if pytorch_count == mlx_count else "❌"
            report.append(f"{status} {component.upper()}:")
            report.append(f"  PyTorch: {pytorch_count} params")
            report.append(f"  MLX: {mlx_count} params")
            report.append("")

        # Decoder detailed analysis
        report.append("🎯 DECODER ANALYSIS")
        if decoder_analysis['indices_match']:
            report.append("✅ Decoder layer indices MATCH!")
        else:
            report.append("❌ Decoder layer indices MISMATCH")

        report.append(f"PyTorch indices: {decoder_analysis['pytorch_indices']}")
        report.append(f"MLX indices: {decoder_analysis['mlx_indices']}")
        report.append(f"PyTorch keys: {decoder_analysis['key_count_pytorch']}")
        report.append(f"MLX keys: {decoder_analysis['key_count_mlx']}")
        report.append("")

        # ViT analysis
        report.append("🖼️ IMAGE TOKENIZER ANALYSIS")
        if vit_analysis['key_count_match']:
            report.append("✅ Image Tokenizer parameter count MATCH!")
        else:
            report.append("❌ Image Tokenizer parameter count MISMATCH")

        report.append(f"PyTorch ViT: {vit_analysis['pytorch_keys']} params")
        report.append(f"MLX ViT: {vit_analysis['mlx_keys']} params")
        report.append("")

        # Apply name mapping for Missing/Extra keys analysis
        name_mapping = self.createNameMapping(pytorch_keys, mlx_keys)

        # Missing/Extra keys based on mapping
        mapped_mlx_keys = set(name_mapping.values())
        missing_in_mlx = pytorch_keys - mapped_mlx_keys

        # Extra MLX keys are those that couldn't be mapped
        unmapped_mlx_keys = mlx_keys - set(name_mapping.keys())
        extra_in_mlx = unmapped_mlx_keys

        if missing_in_mlx:
            report.append("❌ MISSING IN MLX:")
            for key in sorted(list(missing_in_mlx)[:10]):  # Show first 10
                report.append(f"  - {key}")
            if len(missing_in_mlx) > 10:
                report.append(f"  ... and {len(missing_in_mlx) - 10} more")
            report.append("")

        if extra_in_mlx:
            report.append("🆕 EXTRA IN MLX:")
            for key in sorted(list(extra_in_mlx)[:10]):  # Show first 10
                report.append(f"  + {key}")
            if len(extra_in_mlx) > 10:
                report.append(f"  ... and {len(extra_in_mlx) - 10} more")
            report.append("")

        if not missing_in_mlx and not extra_in_mlx:
            report.append("🎉 PERFECT MATCH! All parameters mapped correctly.")

        return "\n".join(report)

    def createNameMapping(self, pytorch_keys: Set[str], mlx_keys: Set[str]) -> Dict[str, str]:
        """MLXキーをPyTorchキーにマッピング"""
        mapping = {}

        for mlx_key in mlx_keys:
            # Apply transformations to match PyTorch naming
            pytorch_key = mlx_key

            # NeRFRendererプレフィックスを除去
            if pytorch_key.startswith('nerf_renderer.') or pytorch_key.startswith('renderer.'):
                parts = pytorch_key.split('.')
                if len(parts) > 1:
                    pytorch_key = '.'.join(parts[1:])

            # Component name transformations
            pytorch_key = pytorch_key.replace('imageTokenizer', 'image_tokenizer')
            pytorch_key = pytorch_key.replace('transformer_backbone', 'backbone')
            pytorch_key = pytorch_key.replace('postProcessor', 'post_processor')
            pytorch_key = pytorch_key.replace('nerf_decoder', 'decoder')

            # ViT LayerNorm transformations
            pytorch_key = pytorch_key.replace('.attention.output.LayerNorm', '.layernorm_after')
            pytorch_key = pytorch_key.replace('.output.LayerNorm', '.layernorm_before')

            # Triplane tokenizer mapping
            if 'triplane_tokenizer.embeddings.weight' in pytorch_key:
                pytorch_key = 'tokenizer.embeddings'

            # Check if transformed key exists in PyTorch
            if pytorch_key in pytorch_keys:
                mapping[mlx_key] = pytorch_key

        return mapping

def main():
    parser = argparse.ArgumentParser(description='Compare MLX and PyTorch model structures')
    parser.add_argument('--pytorch', required=True, help='Path to PyTorch analysis JSON')
    parser.add_argument('--mlx', required=True, help='Path to MLX analysis JSON')
    parser.add_argument('--output', help='Output file for report (optional)')
    parser.add_argument('--component', help='Focus on specific component (decoder, image_tokenizer, etc.)')

    args = parser.parse_args()

    # Check if files exist
    if not Path(args.pytorch).exists():
        print(f"❌ PyTorch file not found: {args.pytorch}")
        sys.exit(1)

    if not Path(args.mlx).exists():
        print(f"❌ MLX file not found: {args.mlx}")
        sys.exit(1)

    # Run comparison
    comparator = StructureComparator(args.pytorch, args.mlx)

    if args.component:
        # Component-specific analysis
        components = comparator.analyze_component_mapping()
        pytorch_comp = components['pytorch'].get(args.component, [])
        mlx_comp = components['mlx'].get(args.component, [])

        print(f"🔍 {args.component.upper()} COMPONENT ANALYSIS")
        print(f"PyTorch: {len(pytorch_comp)} parameters")
        print(f"MLX: {len(mlx_comp)} parameters")
        print("\nPyTorch keys:")
        for key in sorted(pytorch_comp):
            print(f"  {key}")
        print("\nMLX keys:")
        for key in sorted(mlx_comp):
            print(f"  {key}")
    else:
        # Full report
        report = comparator.generate_mapping_report()

        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"✅ Report saved to {args.output}")
        else:
            print(report)

if __name__ == "__main__":
    main()