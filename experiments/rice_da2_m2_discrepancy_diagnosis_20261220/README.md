# DA2とMetashape M2の約7 m不一致の診断

## 要約

保存済み画像別十分統計からPR #12の無補正指標5項目を独立再計算し、全項目が既存値と1e-8以内で一致した。共通M2マスク上では、C0 epoch20＋P0のBiasが+7.0228 m、E3 epoch5＋B3が+7.0689 mであり、残差の絶対量のほぼ全てが正方向である。ただしBiasを除いてもRMSEは約0.64〜0.66 m残り、pooled Pearson相関は改善しない。したがって約7 mの水準差は大きな要因だが、それだけで空間パターンの不一致は説明できない。

同一評価画素で当てはめた線形補正、画像を5つの連続ブロックに分けたholdout診断は、いずれもM2に対する診断値であり、正式性能や別撮影への校正結果ではない。M2は独立測量真値ではない。

## 内容

- [`report_ja.md`](report_ja.md)：データ監査、定量結果、コード監査、限界を含む詳細報告
- [`PLAN_JA.md`](PLAN_JA.md)：目的、前提、検証範囲
- [`STATUS_JA.md`](STATUS_JA.md)：確認済み事項と未確認事項
- [`results/summary_public.json`](results/summary_public.json)：画像名や個別座標を含まない集計
- [`results/m2_distribution_public.json`](results/m2_distribution_public.json)：M2画素分布の匿名集計
- [`verification/audit_summary.json`](verification/audit_summary.json)：入力整合・再集計の監査結果
- [`figures/aggregate_depth_diagnostics.svg`](figures/aggregate_depth_diagnostics.svg)：深度平均・標準偏差、補正診断RMSE
- [`figures/image_mean_distribution.svg`](figures/image_mean_distribution.svg)：匿名化した画像ごとの平均深度分布
- [`scripts/recompute_sufficient_stats.py`](scripts/recompute_sufficient_stats.py)：画像別十分統計CSVの再集計
- [`scripts/audit_m2_arrays.mjs`](scripts/audit_m2_arrays.mjs)：M2配列とマスクのshape・dtype・値域・集計監査
- [`scripts/build_public_summary.py`](scripts/build_public_summary.py)：private-source集計から公開JSONを作成
- [`scripts/make_figures.py`](scripts/make_figures.py)：公開集計JSONからの図作成

## 再現方法

非公開のレビュー用ZIPから `per_image_metrics.csv` を、非公開実験保存先からM2のRGB整列深度とマスクを用意する。以下はファイル名や私有保存先を公開記録へ記載せずに実行する例である。

```powershell
python scripts/recompute_sufficient_stats.py <private-per-image-metrics.csv> results/summary_public.json --expected-summary <private-summary.json>
node scripts/audit_m2_arrays.mjs <private-M2-depth-dir> <private-M2-mask-dir> <private-per-image-metrics.csv> results/m2_distribution_private.json
python scripts/make_figures.py results/summary_public.json figures
```

入力CSV、M2配列、予測配列、画像別の数値やハッシュは公開リポジトリに含めていない。M2スクリプトは集計結果のみを出力し、画像名やファイルパスを結果JSONへ書かない。

## データ利用上の制約

レビューZIPには2条件各105枚の画像別十分統計、provenance、run完了記録、代表図が含まれていた。生のDA2予測配列は含まれない。予測NPZの個別ハッシュ欄はCSVに存在するが、NPZ本体がないため照合していない。12.27 GBの全結果アーカイブはダウンロードしていない。

M2は撮影位置GNSSを用いた尺度設定を含む写真測量深度であり、地上基準点に対する真値ではない。M2に対する診断結果を絶対深度精度として解釈してはならない。

