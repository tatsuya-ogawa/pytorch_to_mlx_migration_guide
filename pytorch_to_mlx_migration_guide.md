# PyTorch to MLX Migration Guide

このドキュメントでは、PyTorch で実装されたモデルを MLX へ移行する際の手順と注意点を整理します。

## Table of Contents
- [1. イントロダクション](#1-イントロダクション)
- [2. 前提条件とゴール](#2-前提条件とゴール)
- [3. 移行全体像](#3-移行全体像)
- [4. 開発環境の準備](#4-開発環境の準備)
- [5. プロジェクト構成の比較](#5-プロジェクト構成の比較)
- [6. フレームワークの概念差分](#6-フレームワークの概念差分)
- [7. モデル移行ステップ](#7-モデル移行ステップ)
  - [7.1 モデル定義の移植](#71-モデル定義の移植)
  - [7.2 レイヤーと演算のマッピング](#72-レイヤーと演算のマッピング)
  - [7.3 学習ループと最適化](#73-学習ループと最適化)
  - [7.4 データローダー／前処理](#74-データローダー前処理)
- [8. 動作検証とデバッグ](#8-動作検証とデバッグ)
  - [8.1 重みグラフ整合性チェック](#81-重みグラフ整合性チェック)
  - [8.2 中間テンソルの抽出と比較](#82-中間テンソルの抽出と比較)
  - [8.3 safetensor レポート生成](#83-safetensor-レポート生成)
- [9. パフォーマンス最適化](#9-パフォーマンス最適化)
- [10. よくある課題と対処法](#10-よくある課題と対処法)
- [11. 追加リソース](#11-追加リソース)

## 1. イントロダクション

## 2. 前提条件とゴール

## 3. 移行全体像

## 4. 開発環境の準備

## 5. プロジェクト構成の比較

## 6. フレームワークの概念差分

## 7. モデル移行ステップ

### 7.1 モデル定義の移植

### 7.2 レイヤーと演算のマッピング

PyTorch ↔ MLX のテンソル次元差異により、そのままでは学習済み重みが適用できないコンポーネントが複数存在します。典型的な移行では主に以下の変換を押さえておきます。

- `Conv2d` 重み: PyTorch `[out, in, h, w]` → MLX `[out, h, w, in]`
- `ConvTranspose2d` 重み: PyTorch `[in, out, h, w]` → MLX `[out, h, w, in]`
- `Linear`/`Embedding` 重み: PyTorch 側の転置が必要な場合がある（ViT やトークナイザ周り）

このリポジトリに含まれるユーティリティ `tools/pytorch_mlx/weight_mapping_analyzer.py` は、PyTorch/MLX 双方の JSON 解析結果を比較し、どのキーにどの変換を適用すべきかをレポート化します。移行対象モデルでも同様の JSON（`torch.nn.Module.state_dict()` をダンプしたメタ情報）を作成し、スクリプトを以下のように実行してください。

```bash
python tools/pytorch_mlx/weight_mapping_analyzer.py \
  --pytorch /path/to/pytorch_analysis.json \
  --mlx /path/to/mlx_analysis.json \
  --export-plan weight_plan.json
```

出力される `shape_transformations` セクションをもとに、MLX 実装側のローダーや重みコンバータへ転置処理を組み込みます（例: Swift 実装では `applyWeightTransformation` のようなヘルパー関数を用意して一括変換する）。

### 7.3 学習ループと最適化

### 7.4 データローダー／前処理

## 8. 動作検証とデバッグ

### 8.1 重みグラフ整合性チェック

移行した MLX モデルが **元の PyTorch 重み構造と完全に一致しているか** を検証するため、このリポジトリには重みグラフ（パラメータキーと形状の DAG）を比較するユーティリティが同梱されています。ポイントは以下の 3 段階です。

1. **PyTorch 側の解析 JSON を作成**  
   `tools/pytorch_mlx/export_state_metadata.py` を利用すると、PyTorch のチェックポイントから `pytorch_analysis.json` を生成できます。サンプルフォーマットは `tools/pytorch_mlx/examples/pytorch_analysis.json` を参照してください。

2. **MLX 側の解析 JSON を作成**  
   MLX モジュールの `parameters()` から同様のメタ情報を収集し、`mlx_analysis.json` として保存します。フォーマット例は `tools/pytorch_mlx/examples/mlx_analysis.json` を参照し、自分の MLX 実装でも同じ構造の JSON を生成します（例：Python 側で `for name, param in module.parameters():` を走査して辞書化し、`json.dump` する）。

3. **構造比較スクリプトを実行**  
    `tools/pytorch_mlx/structure_comparator.py` を使うと、欠損キーや形状不一致をセクション別にレポートできます。

   ```bash
   python tools/pytorch_mlx/structure_comparator.py \
     --pytorch /path/to/pytorch_analysis.json \
     --mlx /path/to/mlx_analysis.json
   ```

レポートにはコンポーネント別のカバレッジ、欠損キー一覧、余分な MLX パラメータがまとめられるため、重み転置処理の漏れや命名の齟齬を素早く特定できます。CI などに組み込んで継続的に重みグラフの整合性を確認すると安心です。

### 8.2 中間テンソルの抽出と比較

重みがロードできても、各層の出力が一致しているとは限りません。PyTorch と MLX の中間テンソルを safetensor 形式で保存し、逐次比較するワークフローを確立するとデバッグが効率化します。

1. **PyTorch でフックを登録して抽出**
   ```python
   from safetensors.torch import save_file

   activations = {}

   def capture(name):
       def hook(_, __, output):
           activations[name] = output.detach().cpu()
       return hook

   for name, module in model.named_modules():
       if name in {"encoder.block0", "decoder.layer3"}:  # 追跡したい層だけ選択
           module.register_forward_hook(capture(name))

   _ = model(input_batch)
   save_file({k: v for k, v in activations.items()}, "pytorch_activations.safetensors")
   ```

2. **MLX で同等のテンソルを保存**  
   MLX では forward 実行後に対象モジュールの出力を辞書に集約し、`safetensors.numpy.save_file` を使って保存します。
   ```python
   import mlx.core as mx
   from safetensors.numpy import save_file

   mlx_outputs = {}
   def collect(name, array):
       mlx_outputs[name] = mx.array(array).asnumpy()

   # フック相当のコールバックをモデルに組み込み、出力を収集
   output = mlx_model(input_batch, callback=collect)
   save_file(mlx_outputs, "mlx_activations.safetensors")
   ```

3. **サンプルごとの整合性を確認**  
   同じ入力・同じバッチ順序を維持し、dtype やスケーリングの違いがないかを事前にチェックします（例: 正規化済みかどうか、MLX 側で `mx.float32` に変換されているかなど）。

### 8.3 safetensor レポート生成

保存した 2 つの safetensor ファイルを比較すると、テンソル単位での誤差統計を可視化できます。`tools/pytorch_mlx/comparison/safetensor_visualizer.py` を利用すると平均誤差・最大誤差・ヒストグラムなどを自動生成できます。

```bash
python tools/pytorch_mlx/comparison/safetensor_visualizer.py \
  pytorch_activations.safetensors \
  mlx_activations.safetensors \
  --output_dir ./safetensor_debug
```

出力される `safetensor_comparison_report.json` とグラフ（オプション）は、どの層で差分が生じているかを素早く特定するのに役立ちます。とくに以下をチェックします。

- **ヒストグラムの位置合わせ**: 形が似ていても X 軸の開始／終了がずれていれば値域がずれている可能性があります。軸範囲を揃えて再描画し、ピーク位置が一致しているかを確認します。
- **散布図の対角線**: File1 vs File2 の散布図が対角線上に乗らない場合、局所的に符号やスケールがずれている箇所が特定できます。

ズレが見つかった場合は、該当レイヤーの処理順序（転置、ブロードキャスト、dtype キャストなど）を重点的にデバッグしてください。

## 9. パフォーマンス最適化

## 10. よくある課題と対処法

## 11. 追加リソース
