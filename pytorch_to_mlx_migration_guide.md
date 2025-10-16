# PyTorch to MLX Migration Guide

このドキュメントは、PyTorch で実装されたモデルを Swift/MLX に移植したい方向けのガイドです。Core ML ではそのまま表現が難しい複雑なモデルでも、MLX を使って Swift で直接実装・検証する際の手順と注意点を整理しています。

## Table of Contents
- [1. イントロダクション](#1-イントロダクション)
- [2. 開発環境の準備](#2-開発環境の準備)
- [3. フレームワークの概念差分](#3-フレームワークの概念差分)
- [4. モデル移行ステップ](#4-モデル移行ステップ)
  - [4.1 モデル定義の移植](#41-モデル定義の移植)
  - [4.2 レイヤーと演算のマッピング](#42-レイヤーと演算のマッピング)
  - [4.3 学習ループと最適化](#43-学習ループと最適化)
  - [4.4 データローダー／前処理](#44-データローダー前処理)
- [5. 動作検証とデバッグ](#5-動作検証とデバッグ)
  - [5.1 重みグラフ整合性チェック](#51-重みグラフ整合性チェック)
  - [5.2 中間テンソルの抽出と比較](#52-中間テンソルの抽出と比較)
  - [5.3 safetensor レポート生成](#53-safetensor-レポート生成)
- [6. パフォーマンス最適化](#6-パフォーマンス最適化)
- [7. よくある課題と対処法](#7-よくある課題と対処法)

## 1. イントロダクション

PyTorch 側の実装をそのまま Core ML へ落とし込むのが難しい場合でも、Swift/MLX を用いればモデル構造をほぼ等価に再現し、Metal を活かした最適化やデバッグを行えます。本ガイドはその移植作業を段階的に進めるためのチェックリストとノウハウをまとめたものです。

## 2. 開発環境の準備

1. **Xcode プロジェクトを作成**  
   - Xcode 15 以降で macOS アプリまたは Swift Package を新規作成し、ターゲットは Apple Silicon（arm64）を指定します。  
   - MLX を利用する場合は Swift 5.9 以上、macOS 13 以上をサポート対象に含めてください。

2. **MLX Swift パッケージを追加**  
   - Xcode の `File > Add Packages...` から `https://github.com/ml-explore/mlx-swift` を指定し、`main` ブランチもしくは安定版のタグを選択して追加します。  
   - プロジェクト設定で追加した MLX パッケージをターゲットの「Frameworks, Libraries, and Embedded Content」にリンクします。

3. **MLX 利用の初期セットアップ**  
   - 必要に応じて Metal 実行権限を追加し（`App Sandbox > Hardware > GPU`）、`Info.plist` の設定も合わせます。  
   - Swift/MLX が主幹フレームワークですが、重み変換や比較のような補助作業は Python ベースのツールを併用するケースがあります。必要に応じて `uv` や `venv` で軽量な Python 環境を作り、Swift プロジェクトとは分離して管理すると検証がスムーズです。
   - 元の PyTorch リポジトリは Xcode プロジェクトと並列ディレクトリとして clone し、Swift 側の `.gitignore` に追加しておくと差分管理が楽になります。`state_dict` の参照やスクリプトの流用を行う際にすぐアクセスでき、誤って Swift リポジトリに混入させるリスクも避けられます。

## 3. フレームワークの概念差分

MLX は遅延評価（lazy evaluation）を採用しており、テンソル演算は必要になる瞬間まで実行されません。そのため、デバッグ時に `tensor.asnumpy()` や `MLX.eval(_)` などで明示的に評価しないとメモリ確保やカーネル実行が起きたか把握しづらい点に注意してください。特に推論中に不自然なメモリ消費が現れた場合は、どのタイミングで評価されているかを意識しながらログを仕込むと原因を掴みやすくなります。

## 4. モデル移行ステップ

PyTorch のモデル階層を MLX に写す作業は基本的に地道な移植作業です。まずは `state_dict` のキー構造を洗い出し、Swift 側でも同じ入れ子構造を `Module` と `@ModuleInfo` で再現していきます。  
手元で一つずつ写していくのが確実ですが、重複作業を減らしたいときは AI コードアシスタント（例: Codex/ChatGPT）に **移行計画用のプロンプト** を渡して補助的にコードを生成させると効率的です。プロンプトには以下のような情報を含めるとよいでしょう。

- 対象となる PyTorch モジュールのファイル／クラス名
- 重要な層ごとの役割と入出力形状、`state_dict` のキー例
- MLX で実装したい Swift モジュール構造（`@ModuleInfo(key:)` を含む命名規則）
- 既存のユーティリティや推論エントリポイント（`callAsFunction` など）の意図

例:
```
You are helping migrate this PyTorch module to Swift/MLX.
Input: (attach PyTorch class definition and sample state_dict keys)
Goal: Produce a Swift Module with @ModuleInfo annotations that mirrors the hierarchy.
Ensure the generated code keeps the same parameter names and shapes.
```

自動生成されたコードはそのままでは動かないことも多いので、レビューしながら最終的には手動で仕上げる前提で活用してください。

### 4.1 モデル定義の移植

Swift/MLX で PyTorch モデルを再構築する際は、**モジュール階層とパラメータキーの命名**を揃えることが最重要です。MLX Swift の `Module` には `@ModuleInfo(key:)` アトリビュートが用意されており、これを付与することで生成されるパラメータキーを PyTorch 側と一致させることができます。

```swift
final class TripoNeRFMLP: Module {
    @ModuleInfo(key: "layers")
    var layers: [Linear]

    init(layerSizes: [Int]) {
        self.layers = layerSizes.windows(ofCount: 2).map { sizes in
            Linear(inputSize: sizes.first!, outputSize: sizes.last!)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        layers.dropLast().reduce(x) { $1($0).gelu() }
        return layers.last!(x)
    }
}
```

- `@ModuleInfo(key: "layers")` は、MLX が生成するパラメータキーを `layers.0.weight` のように整形し、PyTorch 側の `decoder.layers.0.weight` などと直接対応づけられるようにします。
- 入れ子構造（トークナイザ、Transformer ブロック、アップサンプラ等）でも同様にキーを宣言し、PyTorch の `state_dict` 階層と対称になるように命名します。階層ごとに Swift の `Module` を分割し、それぞれ `@ModuleInfo` でキーを付けると、`transformer_blocks.0.attn1.to_q.weight` のように PyTorch と一致したパスが得られます。
  ```swift
  final class Transformer1D: Module {
      @ModuleInfo(key: "transformer_blocks")
      private var blocks: [BasicTransformerBlock]
  }

  final class BasicTransformerBlock: Module {
      @ModuleInfo(key: "attn1")
      private var selfAttention: Attention

      @ModuleInfo(key: "attn2")
      private var crossAttention: Attention

      @ModuleInfo(key: "ff")
      private var feedForward: FeedForward
  }
  ```
- Swift 側の `Module` が `ModuleList` などのコンテナを持つ場合は、格納順序を PyTorch 実装と揃えたうえで `@ModuleInfo` を設定してください（例: `@ModuleInfo(key: "transformer_blocks") var blocks: [BasicTransformerBlock]`）。

この命名が揃っていると、後述の `weight_mapping_analyzer.py` や `structure_comparator.py` といったツールが、PyTorch ↔ MLX のキー対応を自動で解析できます。逆にキーがずれていると、差分が多数検出されるため、**Swift 実装を組む段階で命名規約をまとめて決める**ことを推奨します。

### 4.2 レイヤーと演算のマッピング

PyTorch ↔ MLX のテンソル次元差異により、そのままでは学習済み重みが適用できないコンポーネントが複数存在します。典型的な移行では主に以下の変換を押さえておきます。

- `Conv2d` 重み: PyTorch `[out, in, h, w]` → MLX `[out, h, w, in]`
- `ConvTranspose2d` 重み: PyTorch `[in, out, h, w]` → MLX `[out, h, w, in]`
- `Linear`/`Embedding` 重み: PyTorch 側の転置が必要な場合がある（ViT やトークナイザ周り）

このリポジトリに含まれるユーティリティ `tools/pytorch_mlx/weight_mapping_analyzer.py` は、PyTorch/MLX 双方の JSON 解析結果を比較し、どのキーにどの変換を適用すべきかをレポート化します。移行対象モデルでも同様の JSON（`torch.nn.Module.state_dict()` をダンプしたメタ情報）を作成し、スクリプトを以下のように実行してください。

```bash
python3 tools/pytorch_mlx/weight_mapping_analyzer.py \
  --pytorch /path/to/pytorch_analysis.json \
  --mlx /path/to/mlx_analysis.json \
  --export-plan weight_plan.json
```

出力される `shape_transformations` セクションをもとに、MLX 実装側のローダーや重みコンバータへ転置処理を組み込みます（例: Swift 実装では `applyWeightTransformation` のようなヘルパー関数を用意して一括変換する）。

### 4.3 学習ループと最適化

MLX Swift は学習用の API も備えているため、基本的には MLX のチュートリアル通りに `Optimizer` と `autograd` を組み合わせれば学習ループを構築できます。PyTorch の学習コードを Swift に置き換える際も、`loss.backward()` → `optimizer.step()` に相当する処理は MLX の `Grad` と最適化器で代替可能です。ただし、学習途中で Metal カーネルによるカスタム処理（例: 特殊な勾配操作や GPU 上の手続き処理）を挟んでいる場合はそのまま移植できないので、Swift 側でMLXで同等の機構を用意するか、Metalでbackward処理を実装する必要があります。

### 4.4 データローダー／前処理

前処理に関して特別な手順はありませんが、**入力の差異がモデル出力不一致の原因になることが非常に多い**点には注意してください。PyTorch 側と MLX 側でリサイズや正規化の順序がわずかに違っているだけでも、後段の比較がリセットされ続けます。最初に入力テンソル自体を safetensor でエクスポートし、PyTorch → MLX へコピーしたものがビット単位で一致しているか確認してから移行作業を進めると安心です。

## 5. 動作検証とデバッグ

MLX への移行後は、**最終出力または中間出力を safetensor 形式で保存し、PyTorch 実装と一致比較する**のが最も確実です。精度確認を数値的に行うことで、目視では気付けない差分も迅速に検知できます。

### 5.1 重みグラフ整合性チェック

移行した MLX モデルが **元の PyTorch 重み構造と完全に一致しているか** を検証するため、このリポジトリには重みグラフ（パラメータキーと形状の DAG）を比較するユーティリティが同梱されています。ポイントは以下の 3 段階です。

1. **PyTorch 側の解析 JSON を作成**  
   `tools/pytorch_mlx/export_state_metadata.py` を利用すると、PyTorch のチェックポイントから `pytorch_analysis.json` を生成できます。サンプルフォーマットは `tools/pytorch_mlx/examples/pytorch_analysis.json` を参照してください（コマンド例: `python3 tools/pytorch_mlx/export_state_metadata.py checkpoint.ckpt`）。

2. **MLX 側の解析 JSON を作成**  
   MLX モジュールの `parameters()` から同様のメタ情報を収集し、`mlx_analysis.json` として保存します。フォーマット例は `tools/pytorch_mlx/examples/mlx_analysis.json` を参照し、自分の MLX 実装でも同じ構造の JSON を生成します（Swift/MLX 側でエクスポート API を用意するか、補助的に Python スクリプトへ出力するなど）。
   なお、PyTorch からダンプした `pytorch_analysis.json` を Swift プロジェクト側に持ち込み、比較時に直接読み込めるよう `Bundle` 内へ配置しておくと、アプリから即座に構造検証を回すことができ効率的です。

3. **構造比較スクリプトを実行**  
    `tools/pytorch_mlx/structure_comparator.py` を使うと、欠損キーや形状不一致をセクション別にレポートできます。

   ```bash
   python3 tools/pytorch_mlx/structure_comparator.py \
     --pytorch /path/to/pytorch_analysis.json \
     --mlx /path/to/mlx_analysis.json
   ```

レポートにはコンポーネント別のカバレッジ、欠損キー一覧、余分な MLX パラメータがまとめられるため、重み転置処理の漏れや命名の齟齬を素早く特定できます。CI などに組み込んで継続的に重みグラフの整合性を確認すると安心です。

### 5.2 中間テンソルの抽出と比較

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

### 5.3 safetensor レポート生成

保存した 2 つの safetensor ファイルを比較すると、テンソル単位での誤差統計を可視化できます。`tools/pytorch_mlx/comparison/safetensor_visualizer.py` を利用すると平均誤差・最大誤差・ヒストグラムなどを自動生成できます。

```bash
python3 tools/pytorch_mlx/comparison/safetensor_visualizer.py \
  pytorch_activations.safetensors \
  mlx_activations.safetensors \
  --output_dir ./safetensor_debug
```

出力される `safetensor_comparison_report.json` とグラフ（オプション）は、どの層で差分が生じているかを素早く特定するのに役立ちます。とくに以下をチェックします。

- **ヒストグラムの位置合わせ**: 形が似ていても X 軸の開始／終了がずれていれば値域がずれている可能性があります。軸範囲を揃えて再描画し、ピーク位置が一致しているかを確認します。
- **散布図の対角線**: File1 vs File2 の散布図が対角線上に乗らない場合、局所的に符号やスケールがずれている箇所が特定できます。

ズレが見つかった場合は、該当レイヤーの処理順序（転置、ブロードキャスト、dtype キャストなど）を重点的にデバッグしてください。

## 6. パフォーマンス最適化

- **Autorelease Pool の活用**  
  Swift/MLX では Metal テクスチャや大規模テンソルの生成／破棄が頻繁に発生します。特にメモリが限られたモバイル環境では、重い処理ブロックを `autoreleasepool { ... }` で包み、不要になった一時オブジェクトを早期に解放する習慣を付けてください。

  ```swift
  autoreleasepool {
      let frame = renderer.render(sceneCodes: codes)
      // frame を使い終わったら自然に解放される
  }
  ```

- **MLX GPU キャッシュのクリア**  
  大量の推論を連続実行する場合、MLX の GPU キャッシュにメモリが蓄積されます。メモリプレッシャーが高まったら `MLX.GPU.default.clearMemoryPool()` などで明示的にキャッシュを解放し、クラッシュを防ぎます。

  ```swift
  import MLX

  func resetGPUMemory() {
      MLX.GPU.default.clearMemoryPool()
  }
  ```

- **チャンク処理（バッチ分割）**  
  高解像度トークナイザやボリュームレンダリングなど、ピーク時のメモリ使用量が大きい処理は入力をチャンクに分割して順次処理します。例えば 64x64 のトライプレーンを 16x16 ブロック単位で処理し、結果を結合することでメモリ使用量を抑制できます。

- **CPU/GPU の役割整理**  
  MLX は GPU に処理を投げますが、前処理や後処理は CPU で実行しているケースが多いです。GPU 側のバッファを必要以上に保持しないようにし、`mx.array` を `asnumpy()` するタイミングも慎重に判断します。

## 7. よくある課題と対処法

- **Marching Cubes の代替実装**  
  MLX には PyTorch のような `torchvision.ops.marching_cubes` 相当のライブラリがありません。逆伝播が不要な用途であれば、Metal Shading Language (MSL) でカスタムシェーダーを実装し、Swift から呼び出す構成が必要になります。このリポジトリでは `TripoSRMlx/TripoSRMlx/Shaders/GridSample.metal` のように Metal カーネルを用意し、Swift 側でバッファを構築して実行しています。
- **GPU/Metal 標準ライブラリの差異**  
  PyTorch で CUDA カーネルに頼っていた処理は、MLX では Metal または CPU 実装を自作する必要があります。`simd` ベースの Swift 実装や Metal コンピュートシェーダーを活用し、必要に応じて `MLXNN` の演算と組み合わせてください。
- **Autograd の未対応部位**  
  MLX は autograd をサポートしていますが、すべての演算が PyTorch と同じ勾配を持つとは限りません。特殊演算を追加する場合、勾配伝播が必要かどうかを明確にし、必要なら Swift 側でカスタム勾配を定義するか、学習部分を Python/PyTorch で維持するなどの判断が求められます。
- **ファイル I/O とフォーマット差異**  
  PyTorch の `.pt` 形式と MLX の `.npz`/`.safetensors` では保存形式が異なります。重み移行の際は、提供されているコンバータ（`convert_triposr_to_mlx.py`）や自作ユーティリティで形式の差を吸収し、`weight_mapping_analyzer.py` などで検証してください。

## 8. 追加リソース

- このガイドラインを適用して移行したリポジトリ: [TripoSRMlx](https://github.com/tatsuya-ogawa/TripoSRMlx)
