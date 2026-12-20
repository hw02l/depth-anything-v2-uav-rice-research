import fs from 'node:fs/promises';
import path from 'node:path';

const [depthDir, maskDir, csvPath, outputPath] = process.argv.slice(2);
if (![depthDir, maskDir, csvPath, outputPath].every(Boolean)) {
  throw new Error('Usage: node audit_m2_arrays.mjs DEPTH_DIR MASK_DIR PER_IMAGE_CSV OUTPUT_JSON');
}
const H = 3648, W = 5472, N = H * W;
const HIST_BINS = 65536, HIST_MAX_M = 80;
const hist = new Float64Array(HIST_BINS);
const histStep = HIST_MAX_M / HIST_BINS;
const csvText = await fs.readFile(csvPath, 'utf8');
const csvLines = csvText.trim().split(/\r?\n/);
const header = csvLines[0].split(',');
const col = Object.fromEntries(header.map((v, i) => [v, i]));
const referenceRows = new Map();
for (const line of csvLines.slice(1)) {
  const row = line.split(',');
  const condition = row[col.condition];
  if (condition !== 'C0-epoch20-P0') continue;
  referenceRows.set(Number(row[col.image_index]), {
    valid: Number(row[col.valid_pixel_count]),
    sum: Number(row[col.reference_sum_m]),
    square: Number(row[col.reference_square_sum_m2]),
  });
}
if (referenceRows.size !== 105) throw new Error('Expected 105 unique reference summary rows');

function npyMeta(buffer) {
  if (buffer[0] !== 0x93 || buffer.toString('ascii', 1, 6) !== 'NUMPY') throw new Error('Bad NPY magic');
  const major = buffer[6];
  let hdrLen, headerStart;
  if (major === 1) { hdrLen = buffer.readUInt16LE(8); headerStart = 10; }
  else if (major === 2 || major === 3) { hdrLen = buffer.readUInt32LE(8); headerStart = 12; }
  else throw new Error(`Unsupported NPY version ${major}`);
  const h = buffer.toString('latin1', headerStart, headerStart + hdrLen);
  const descr = h.match(/['"]descr['"]\s*:\s*['"]([^'"]+)['"]/)?.[1];
  const shape = h.match(/['"]shape['"]\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,?\s*\)/);
  if (!descr || !shape) throw new Error('Could not parse NPY header');
  return { descr, rows: Number(shape[1]), cols: Number(shape[2]), offset: headerStart + hdrLen };
}

let totalValid = 0, sum = 0, square = 0, min = Infinity, max = -Infinity;
let maskOnInvalidDepth = 0, invalidMaskBytes = 0, overflowHigh = 0;
const thresholdCounts = { lt5m: 0, lt6m: 0, lt7m: 0, ge10m: 0, ge20m: 0, ge50m: 0 };
const imageCoverage = [], imageMean = [], imageMin = [], imageMax = [];
let maxAbsSumDiff = 0, maxAbsSquareDiff = 0;
for (let i = 0; i < 105; i++) {
  const label = `DJI_${String(377 + i).padStart(4, '0')}.JPG`;
  const dp = path.join(depthDir, `${label}_depth_z_m.npy`);
  const mp = path.join(maskDir, `${label}_valid_mask.npy`);
  const db = await fs.readFile(dp), mb = await fs.readFile(mp);
  const dm = npyMeta(db), mm = npyMeta(mb);
  if (dm.descr !== '<f4' || mm.descr !== '|u1' || dm.rows !== H || dm.cols !== W || mm.rows !== H || mm.cols !== W) {
    throw new Error('Unexpected dtype or shape in M2 NPY arrays');
  }
  const depth = new Float32Array(db.buffer, db.byteOffset + dm.offset, N);
  const mask = new Uint8Array(mb.buffer, mb.byteOffset + mm.offset, N);
  let n = 0, s = 0, ss = 0, lo = Infinity, hi = -Infinity;
  for (let k = 0; k < N; k++) {
    const m = mask[k];
    if (m !== 0 && m !== 1) invalidMaskBytes++;
    if (!m) continue;
    const v = depth[k];
    if (!Number.isFinite(v) || v <= 0) { maskOnInvalidDepth++; continue; }
    n++; s += v; ss += v * v;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
    if (v < 5) thresholdCounts.lt5m++;
    if (v < 6) thresholdCounts.lt6m++;
    if (v < 7) thresholdCounts.lt7m++;
    if (v >= 10) thresholdCounts.ge10m++;
    if (v >= 20) thresholdCounts.ge20m++;
    if (v >= 50) thresholdCounts.ge50m++;
    if (v >= 0 && v < HIST_MAX_M) hist[Math.min(HIST_BINS - 1, Math.floor(v / histStep))]++;
    else if (v >= HIST_MAX_M) overflowHigh++;
  }
  const expected = referenceRows.get(i);
  if (!expected || n !== expected.valid) throw new Error(`M2 valid count mismatch at pair ${i}`);
  maxAbsSumDiff = Math.max(maxAbsSumDiff, Math.abs(s - expected.sum));
  maxAbsSquareDiff = Math.max(maxAbsSquareDiff, Math.abs(ss - expected.square));
  totalValid += n; sum += s; square += ss;
  min = Math.min(min, lo); max = Math.max(max, hi);
  imageCoverage.push(n / N); imageMean.push(s / n); imageMin.push(lo); imageMax.push(hi);
}

function quantile(p) {
  const target = p * totalValid;
  let c = 0;
  for (let b = 0; b < HIST_BINS; b++) {
    c += hist[b];
    if (c >= target) return {approx_m: (b + 0.5) * histStep, bin_width_m: histStep};
  }
  return null;
}
function stats(a) {
  const s = [...a].sort((x, y) => x - y);
  const q = (p) => {
    const pos = (s.length - 1) * p, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  return {min: s[0], max: s.at(-1), mean: s.reduce((x, y) => x + y, 0) / s.length,
    median: q(.5), p01: q(.01), p05: q(.05), p25: q(.25), p75: q(.75), p95: q(.95), p99: q(.99)};
}
const result = {
  basis: 'local M2 RGB-aligned depth and uint8 mask arrays; raw DA2 prediction arrays not read',
  audit: {image_pairs: 105, shape: [H, W], depth_dtype: 'little-endian float32', mask_dtype: 'uint8',
    total_masked_valid_pixels: totalValid, sum_difference_from_saved_image_sufficient_stats_max_m: maxAbsSumDiff,
    squared_sum_difference_max_m2: maxAbsSquareDiff, mask_on_nonfinite_or_nonpositive_depth: maskOnInvalidDepth,
    nonbinary_mask_bytes: invalidMaskBytes, valid_depths_at_or_above_histogram_limit: overflowHigh,
    M2_valid_pixel_threshold_counts: thresholdCounts},
  pooled_pixel_distribution_on_M2_mask: {count: totalValid, min_m: min, max_m: max,
    mean_m: sum / totalValid, sd_m: Math.sqrt(square / totalValid - (sum / totalValid) ** 2),
    histogram_quantiles_approx: {p01: quantile(.01), p05: quantile(.05), p25: quantile(.25), p50: quantile(.50), p75: quantile(.75), p95: quantile(.95), p99: quantile(.99)},
    quantile_method: `65,536-bin histogram over 0-${HIST_MAX_M} m; bin width ${histStep} m`},
  equal_weight_per_image_summary: {valid_fraction: stats(imageCoverage), M2_mean_m: stats(imageMean),
    M2_min_m: stats(imageMin), M2_max_m: stats(imageMax)},
};
await fs.writeFile(outputPath, JSON.stringify(result, null, 2) + '\n', 'utf8');
console.log(JSON.stringify(result.audit));
console.log(JSON.stringify(result.pooled_pixel_distribution_on_M2_mask));
console.log(`saved aggregate JSON; no image names or paths emitted`);

