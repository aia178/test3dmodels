# ⚡ RoomFit Colab GPU ワーカー（超高精度 3D 復元ガイド）

Google Colab の GPU（**T4 / L4 / A100**）を使って、RoomFit の部屋復元を **15〜60 秒・超高精度（Gated Global BA + 1.5cm TSDF 3D メッシュ `mesh.glb`）** で実行するためのバックエンド一式です。

---

## 1. 商用利用可能な 100% オープンソース構成

RoomFit の本番方針（Apache-2.0 / MIT / BSD-3 のみ）に完全準拠しており、非商用（CC BY-NC）のモデル重みは一切使用しません。

| ステージ | 採用技術 | ライセンス | 役割 |
| :--- | :--- | :--- | :--- |
| 特徴抽出・マッチング | **ALIKED** + **LightGlue** | BSD-3 / Apache-2.0 | 白い壁・屋内でも強い高密度対応点抽出 |
| グローバル BA | **pycolmap / GLOMAP** + Ceres BA | BSD-3 | 正確なカメラ姿勢 (`<0.1°`)・焦点距離・レンズ歪み `(k1, k2, p1, p2)`・ループ閉じ |
| 実寸スケール固定 | **AprilTag 36h11 多視点 DLT 三角測量** / **ARCore RANSAC Sim(3)** | Apache-2.0 | サブ cm〜2–3% の実寸スケール確定（EIV 縮小バイアスなし） |
| 密な 3D 深度推定 | **MapAnything-Apache** (`<=24枚`) / **DA3-BASE** (`25〜80枚`) | Apache-2.0 | 歪み補正済み画像 + BA 厳密姿勢での密な深度推定＋視点別対数比スケール合わせ |
| 3D メッシュ統合 | **Open3D `ScalableTSDFVolume` (1.5cm)** + **trimesh** | MIT | 3〜10cm の柱・出っ張りを保持した滑らかな 3D メッシュ（`mesh.glb`）を生成 |

---

## 2. Google AI Plan / Colab GPU の選び方

1. [Google Colab](https://colab.research.google.com/) を開き、`colab/RoomFit_GPU_Worker.ipynb` をアップロードします。
2. メニューの **ランタイム → ランタイムのタイプを変更** から GPU を選択します：
   - **L4（24GB VRAM・推奨）**：20〜80 枚の写真でも高速かつ安定（1 部屋あたり約 20〜60 秒）。Google AI Plan / Colab Pro のクレジット消費も軽めです。
   - **T4（16GB VRAM・無料枠でも利用可）**：最大 24〜40 枚程度まで快適（高解像度 BA + MapAnything / DA3-BASE + TSDF 対応）。
   - **A100（40/80GB VRAM）**：80 枚の大型部屋でも最速（約 15〜30 秒）。
3. クレジット残量は Colab 右上の **RAM / ディスク表示 → リソースを表示** から確認できます。使い終わったら **ランタイム → ランタイムを接続解除して削除** を押すとクレジット消費を止められます。

---

## 3. 使い方：Mode A（おすすめ・ローカル RoomFit とライブ連携）

普段の RoomFit Web アプリから、そのまま Colab GPU を呼び出せます（最大 80 枚アップロード・Android ARCore `.zip`・3D メッシュ自動表示に対応）。

1. Colab で **セル 1**（依存インストール）と **セル 2**（RoomFit リポジトリ準備）を実行します。
2. **セル 3（Mode A）** を実行すると、画面に以下の 2 行が表示されます：
   ```text
   Colab URL  : https://xxxx-xxxx.trycloudflare.com
   トークン    : <ランダムな Bearer トークン>
   ```
3. ローカル PC で RoomFit を開き、**設定 →「Colab GPU 高精度モード」** に URL とトークンを貼り付けて **「接続テスト＆保存」** を押します。
4. 検出された GPU 名と VRAM が表示されれば完了です！あとは通常どおり写真や Android `.zip` をアップロードするだけで、Colab GPU が `mesh.glb` 付きの超高精度モデルを返します。
5. Colab 停止後は自動的にローカル CPU へ戻せます（「接続失敗時はローカル CPU に自動切替」チェック推奨）。

> 🔒 **セキュリティとプライバシー**：
> - 通信は Cloudflare Quick Tunnel による **HTTPS + ランダム Bearer トークン認証（定数時間比較）** で保護されます。
> - トークン未設定では `colab_server.py` は起動しません。
> - 写真はユーザー自身の Colab ランタイムへ一時送信され、処理終了後に一時ディレクトリから自動削除されます。

---

## 4. 使い方：Mode B（オフライン単体実行）

ローカルサーバーを立てずに Colab 上だけで復元を完結させたい場合：

1. Colab で **セル 1** と **セル 2** を実行します。
2. **セル 4（Mode B）** を実行し、写真（2〜80 枚）または Android ARCore `.zip` をアップロードします。
3. 完了すると `roomfit_gpu_result.roomfit.json`（3D メッシュ `mesh.glb`・点群・計測用写真込み）が自動ダウンロードされます。
4. RoomFit Web アプリのホーム画面 **「部屋ファイルを読み込む」** からそのまま開けます。

---

## 5. トラブルシューティング

- **`BA 登録枚数` が不足してフォールバックになった場合**：手ブレが大きい・隣り合う写真の重なりが少ない・真っ白な壁だけの区間があると、自動的に GPU 版 `MapAnything-Apache` パイプラインへ安全に切り替わります（復元自体は失敗しません）。BA を効かせたい場合は、隣の写真と **30〜50% 重なるように** ゆっくり撮影してください。
- **Cloudflare URL に接続できない場合**：Colab のランタイムがアイドル停止していないか確認し、セル 3 を再実行して新しい URL とトークンを RoomFit 設定へ貼り直してください。
- **VRAM 不足（OOM）になった場合**：`MODE` を `"fast_da3"` に切り替えるか、写真枚数を 24〜40 枚に減らして再実行してください（`colab_server.py` はジョブを 1 件ずつ直列実行し、毎回 `torch.cuda.empty_cache()` で解放します）。
