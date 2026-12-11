# 2023-09-14 水田UAV画像 Metashape SfM/MVS実験

## 目的

Depth Anything V2の評価用に、水田UAV画像から独立したSfMモデルとカメラ光軸方向のZ深度を生成する実験である。対象は `DJI_0377.JPG`〜`DJI_0481.JPG` の105枚である。別高度の `DJI_0482.JPG` と `DJI_0483.JPG` は含めない。以前のCOLMAP/OpenMVS実験からカメラ姿勢、疎点群、密点群を引き継がず、Metashapeで再構成する。

## 処理方針

CSVに記録された画像名・GNSS位置を用いて、画像参照位置を確認する。CSVは複数カメラの記録を含むため、画像名だけで対象を選んだ後、撮影日、カメラ欄、フォルダ名由来の高度区分、元フォルダも照合する。対象105枚が2023年9月14日、Hasselblad L1D-20c、8m区分のMavic 2 Pro系列に一意に対応しない場合はSfMを開始しない。列名は実データに合わせ、緯度・経度と`GPSAltitudeRef`反映後の高度を読み込む。対象CSVとJPEGのSHA256、ファイルサイズはGPU2の非公開マニフェストに保存する。

画像ペアの候補選定にはSource Reference Preselectionを使う。カメラ位置をSfMのバンドル調整に固定せず、画像特徴点から相対的なカメラ姿勢を推定した後、GNSS位置から全体の3D相似変換を求めてメートル尺度を与える。GNSS重みとして設定した値は処理上の作業仮定であり、測定済みの位置精度ではない。機体GNSSはRTK/PPKではないため、位置合わせ残差を地上真値への誤差や深度精度として扱わない。

深度生成前にSfMの登録枚数、疎点数、再投影誤差、カメラ参照位置との残差を保存する。代表画像でGPUメモリ・処理時間・マップ寸法を確認した後、同じSfMモデルから次の条件を比較する。

| 条件 | 深度品質 | フィルタ |
| --- | --- | --- |
| M1 | High | Mild |
| M2 | Ultra High | Mild |
| M3 | Ultra High | 無効 |
| M4 | Ultra High | Moderate（ノイズの比較が必要な場合のみ） |

設定の機械可読版は [`config/mvs_matrix.json`](config/mvs_matrix.json) にある。

## 深度マップの座標と単位

Metashapeから出る元の深度マップは、カメラ画像の未歪み座標系にある。元JPEGへ単純にリサイズして合わせることはしない。スクリプトはMetashapeのカメラ較正値を使ってJPEG画素から深度マップ座標へ変換し、複数の画素でMetashape APIの投影結果と照合する。変換のサンプル誤差が0.05 pxを超えた場合は停止する。深度の補間では無効画素や画像外をまたがない。

- `depth_native_undistorted/`: Metashapeが生成した未歪み深度マップ。`.npy`と32-bit Float TIFFを保存する。
- `depth_rgb_aligned/`: 元JPEGと同じ画素格子へ較正変換したZ深度。`.npy`、float32、単位mである。
- `depth_rgb_aligned_tif/`: 正式候補M2のRGB格子へ整列済みfloat32 Z深度TIFFである。生成は [`scripts/export_aligned_float_tiff.py`](scripts/export_aligned_float_tiff.py) で再現できる。
- `valid_masks_rgb_aligned/`: JPEG格子の有効画素マスク。値1が有効、0が無効である。
- `rgb_aligned/`: 深度と画素座標を対応させた原JPEGの保全コピー。RGB自体は未加工である。
- `camera_metadata_private/`: 画像別のRGB/深度較正、カメラ変換、チャンク変換、尺度、解像度を記録する。正確な座標系変換を含むため非公開で保存する。

Metashape 2.3.0の`DepthMap` APIは深度画像と較正情報を提供するが、独立した信頼度レイヤーは公開していない。このため、信頼度値は出力せず、有効画素マスクと幾何検証結果を記録する。

尺度はMetashapeのチャンク変換尺度を各深度値に一度だけ乗じる。深度はカメラから見た光軸方向の距離であり、地面標高や稲の草丈ではない。内部カメラ較正の違いによって有効領域が変わるため、深度マップとJPEGの寸法、有効率を画像ごとに記録する。

## GPU2での実行

Metashape Professional 2.3.0のPython APIが使える環境を前提とする。画像、CSV、PSX、ログ、深度配列は非公開の作業領域に置き、Gitには追加しない。

必要な環境変数を設定してから、以下のいずれかのモードを実行する。パスは利用環境のものへ読み替える。

```bash
export RICE_METASHAPE_IMAGES=/path/to/private/images
export RICE_METASHAPE_CSV=/path/to/private/ine_original_2023-09-14.csv
export RICE_METASHAPE_WORK=/path/to/private/work
export RICE_METASHAPE_PYTHON_PACKAGES=/path/to/private/python_packages

python3 scripts/audit_inputs_private.py \
  --images "$RICE_METASHAPE_IMAGES" \
  --csv "$RICE_METASHAPE_CSV" \
  --output "$RICE_METASHAPE_WORK/data_manifest/input_audit_private.json"

RICE_METASHAPE_MODE=sfm /path/to/metashape.sh -r scripts/run_metashape.py
RICE_METASHAPE_MODE=pilot RICE_METASHAPE_VARIANT=M1 /path/to/metashape.sh -r scripts/run_metashape.py
RICE_METASHAPE_MODE=mvs RICE_METASHAPE_VARIANT=M1 /path/to/metashape.sh -r scripts/run_metashape.py
RICE_METASHAPE_MODE=metadata RICE_METASHAPE_VARIANT=M1 /path/to/metashape.sh -r scripts/run_metashape.py
```

SfMを保存した後、`pilot`で代表画像と前後画像を合わせた範囲を処理する。処理時間とメモリを確認後、全105枚の`mvs`を同じ条件で実行する。`metadata`は、保存済みの全105枚プロジェクトからRGBコピーとカメラ較正・姿勢情報だけを補完し、MVSを再計算しない。M4はM3のノイズ評価後、必要な場合に限って実行する。各条件は別ディレクトリへ保存し、既存の深度結果を再利用しない。

RGB整列済みfloat32 TIFFを作成する場合は、NumPyとPillowを利用可能にしてから、出力先ディレクトリが空であることを確認して実行する。

```bash
python3 scripts/export_aligned_float_tiff.py \
  --source "$RICE_METASHAPE_WORK/runs/M2/depth_rgb_aligned" \
  --output "$RICE_METASHAPE_WORK/runs/M2/depth_rgb_aligned_tif" \
  --expected-count 105
```

このスクリプトは既存TIFFを上書きしない。出力は研究用の非公開データであり、Gitには追加しない。

M2/M3の共有有効画素上での差分を再計算する場合は、画像名を明示して非公開JSONへ保存する。

```bash
python3 scripts/compare_mvs_conditions_private.py \
  --work-root "$RICE_METASHAPE_WORK" \
  --variants M2 M3 \
  --images DJI_0420.JPG \
  --output "$RICE_METASHAPE_WORK/reports/m2_m3_comparison_private.json"

PYTHONPATH="$RICE_METASHAPE_PYTHON_PACKAGES" python3 scripts/visualize_private_depths.py \
  --work-root "$RICE_METASHAPE_WORK" \
  --variants M1 M2 M3 \
  --images DJI_0377.JPG DJI_0420.JPG DJI_0481.JPG
```

差分JSONとRGBを含む図は位置情報等を推測できる可能性があるため、GPU2の非公開作業領域に限って保存する。

`pilot`の既定範囲は中心画像の前後2枚である。近傍画像数を変えて試す場合は`RICE_METASHAPE_PILOT_RADIUS`で半径を指定し、`RICE_METASHAPE_PILOT_TAG`に毎回異なる識別子を設定する。識別子ごとに新しい`pilot/<条件>_<識別子>/`へ保存するため、失敗した試行のプロジェクト・ログ・出力を残したまま再試行できる。

## 結果の記録

GPU2での本実験結果は [`report_ja.md`](report_ja.md) と [`results/public_summary.json`](results/public_summary.json) に記録した。有効画素率の集計図は [`figures/public_valid_coverage.svg`](figures/public_valid_coverage.svg) にある。公開記録は集計値に限定し、画像単位のGPS値、内部座標変換、研究室サーバー名、ユーザー名、ライセンス情報、PSX、元画像、CSV、深度配列は含めない。

正式候補はM2（Ultra High、Mild、downscale 1）である。M1より元画像と同じ公称解像度の深度を得られ、M2/M3の比較では無効化フィルタによる有効画素率の増加がほぼなかった。M3に広範なノイズ増加が認められなかったため、計画に従いM4（Moderate）は実行していない。M2の有効画素率中央値は約20.7%であり、深度が存在しない画素が多い。M2は後続評価用の候補であって、絶対精度が確認済みの真値ではない。

M2のRGB画素格子へ整列したfloat32 TIFFは、NPYをPillowのfloatモードでTIFF化し、幅・高さ・32 bit・IEEE float・LZW圧縮を全105枚で検証した。Metashape APIからのネイティブ深度は未歪みカメラ座標にあり、RGB整列出力とは別に保存している。

## 参照資料

- [Metashape Python API Reference 2.3.0](https://www.agisoft.com/pdf/metashape_python_api_2_3_0.pdf)
- [Agisoft公式の深度マップ書き出しスクリプト](https://github.com/agisoft-llc/metashape-scripts/blob/master/src/export_depth_maps_dialog.py)
- [Agisoft公式フォーラム: 深度マップ座標への較正変換とカメラZ深度](https://www.agisoft.com/forum/index.php?topic=13569.0)
