# TripoSR MLX 比較ツールクイックスタート 🚀

MLX実装とPyTorch実装を比較するためのツール群です。

## 📁 ツール構成

### model_utils/
- `mlx_dino_output_copier.py` - MLX DINO vs PyTorch DINO比較
- `python_dino_exporter.py` - PyTorch DINO出力エクスポーター

### tools/pytorch_mlx/
- `export_state_metadata.py` - PyTorchのstate_dictメタデータ抽出
- `weight_mapping_analyzer.py` - weight転置プラン生成
- `structure_comparator.py` - PyTorch/MLXの重みグラフ比較
- `comparison/safetensor_visualizer.py` - safetensor差分の可視化・レポート生成

## 🎯 使用手順

### Step 1: Swift側でMLX出力を生成

#### DINO出力エクスポート
```swift
// TripoSRMlxアプリ内で：
1. メイン画面から"DINO Output Exporter"をクリック
2. 🤖 デモ画像(robot.png)が自動ロード、または"Select New Image"で画像を選択
3. "Process Image"でMLX DINO処理を実行
4. "Save Safetensor"で効率的なsafetensor形式で保存 (推奨)
5. パスがクリップボードにコピーされる
```

#### Scene Codes出力 (今後実装予定)
```swift
// MLX TripoSRでscene_codes出力
1. TripoSR Demoで画像を処理
2. Scene codesをsafetensor形式で保存
```

### Step 2: Python側で比較実行

#### DINO出力比較 (MLX vs PyTorch)
```bash
# Safetensor形式で比較 (推奨)
python model_utils/mlx_dino_output_copier.py image.jpg /tmp/mlx_dino_output_xxx.safetensors

# JSON形式で比較
python model_utils/mlx_dino_output_copier.py image.jpg mlx_output.json

# 結果は ./mlx_comparison_results/ に保存
```

#### Scene Codes比較 (TripoSR実装比較)
```bash
# PyTorch側でscene_codes保存
cd TripoSR
python run.py image.jpg --save-scene-codes --output-dir ./output

# MLXとPyTorchのscene_codes比較
python tools/pytorch_mlx/comparison/safetensor_visualizer.py \
  ./output/0/pytorch_scene_codes.safetensors \
  /tmp/mlx_scene_codes_xxx.safetensors

# 結果は ./safetensor_comparison_results/ に保存
```

#### Safetensor同士の比較 (汎用)
```bash
# 任意の2つのsafetensorファイルを比較
python tools/pytorch_mlx/comparison/safetensor_visualizer.py file1.safetensors file2.safetensors

# カスタム出力ディレクトリ
python tools/pytorch_mlx/comparison/safetensor_visualizer.py file1.safetensors file2.safetensors -o ./my_comparison

# ヘッドレス環境 (可視化なし)
python tools/pytorch_mlx/comparison/safetensor_visualizer.py file1.safetensors file2.safetensors --no_viz
```

## 🚀 新機能

### Safetensor形式サポート
- **高効率**: JSONに比べて軽量で高速
- **MLX IO**: MLX.save()によるネイティブサポート
- **メタデータ**: 処理時間、画像サイズ、プラットフォーム情報を含む

### Scene Codes保存機能 (NEW!)
- **PyTorch TripoSR**: `--save-scene-codes`オプションで出力保存
- **詳細メタデータ**: フレームワーク、モデル、デバイス情報
- **柔軟な形式対応**: dict、tensor、list形式のscene_codesに対応

### デモ画像統合
- **同一画像**: TSRDemoViewと同じrobot.png使用
- **一貫性**: 全てのデモで統一された結果
- **即座にテスト**: インストール直後から動作確認可能

## 📊 出力ファイル

### DINO比較結果
- `comparison_report.json` - 詳細比較データ
- `comparison_visualization.png` - 比較グラフ

### Safetensor比較結果
- `safetensor_comparison_report.json` - 詳細比較レポート
- `safetensor_comparison_visualization.png` - 9つのグラフによる包括的比較

## 🎉 期待される結果

### DINO比較 (正常な実装)
- **相関係数**: > 0.99
- **相対誤差**: < 0.1%
- **形状一致**: ✅

### Scene Codes比較 (同一実装内)
- **相関係数**: > 0.999
- **相対誤差**: < 0.01%
- **形状一致**: ✅

## 🔧 依存関係

```bash
# uvでの環境構築
uv sync

# 必要なパッケージ
- safetensors
- numpy
- matplotlib
- seaborn
- torch
- transformers
- Pillow
- einops
```

## 💡 使用例

### ワークフロー1: DINO実装検証
1. Swift MLXでDINO出力をsafetensor保存
2. Python PyTorchで同じ画像を処理
3. `mlx_dino_output_copier.py`で比較分析

### ワークフロー2: TripoSR実装比較
1. PyTorchで`--save-scene-codes`付きで実行
2. MLX実装でscene_codes保存 (今後実装)
3. `safetensor_comparator.py`で詳細比較

### ワークフロー3: 異なる設定での比較
1. 同じ実装で異なるパラメータで実行
2. 複数のsafetensorファイル生成
3. `safetensor_comparator.py`で設定間の差異を分析

これで効率的な実装比較環境が整いました！🎊
