#!/usr/bin/env python3
"""Create anonymized SVG figures from the public aggregate JSON; stdlib only."""
import argparse
import json
from pathlib import Path


COLORS = {"M2": "#2563eb", "C0 epoch20 + P0": "#ea580c", "E3 epoch5 + B3": "#16a34a"}


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def text(x, y, value, size=14, anchor="middle", fill="#1f2937", transform=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,sans-serif" font-size="{size}" text-anchor="{anchor}" fill="{fill}" {transform}>{esc(value)}</text>'


def write_aggregate(data, out):
    c0 = data["conditions"]["C0-epoch20-P0"]
    e3 = data["conditions"]["E3-epoch5-B3"]
    m2 = data["M2_pixel_distribution"]
    series = [
        ("M2", m2["mean_m"], m2["sd_m"]),
        ("C0 epoch20 + P0", c0["pooled_pixel_moments_on_shared_M2_mask"]["prediction_mean_m"], c0["pooled_pixel_moments_on_shared_M2_mask"]["prediction_sd_m"]),
        ("E3 epoch5 + B3", e3["pooled_pixel_moments_on_shared_M2_mask"]["prediction_mean_m"], e3["pooled_pixel_moments_on_shared_M2_mask"]["prediction_sd_m"]),
    ]
    W, H = 1120, 930
    p = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="930" viewBox="0 0 1120 930">',
         '<title>Aggregate DA2 and Metashape M2 discrepancy diagnostics</title>',
         '<desc>Depth means and standard deviations on the common M2 mask, and uncorrected versus diagnostic-only calibration RMSE.</desc>',
         '<rect width="1120" height="930" fill="white"/>',
         text(W/2, 34, "DA2–M2 aggregate diagnostics (common M2-valid pixels)", 22)]
    # Panel 1: pooled depth mean and standard deviation.
    x0, x1, y0, y1 = 110, 1035, 70, 400
    max_depth = 17.0
    y = lambda v: y1 - (v / max_depth) * (y1-y0)
    p += [text(560, 58, "Pooled depth mean ± pixel standard deviation (m)", 16)]
    for tick in range(0, 17, 2):
        yy = y(tick)
        p += [f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e7eb"/>', text(x0-12, yy+5, tick, 12, "end")]
    p += [f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#374151"/>',
          f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#374151"/>']
    x_positions = [300, 570, 840]
    for (label, mean, sd), x in zip(series, x_positions):
        yy = y(mean)
        top, bottom = y(mean + sd), y(max(0, mean - sd))
        color = COLORS[label]
        p += [f'<rect x="{x-34}" y="{yy:.1f}" width="68" height="{y(0)-yy:.1f}" fill="{color}" opacity="0.85"/>',
              f'<line x1="{x}" y1="{top:.1f}" x2="{x}" y2="{bottom:.1f}" stroke="#111827" stroke-width="2"/>',
              f'<line x1="{x-8}" y1="{top:.1f}" x2="{x+8}" y2="{top:.1f}" stroke="#111827" stroke-width="2"/>',
              f'<line x1="{x-8}" y1="{bottom:.1f}" x2="{x+8}" y2="{bottom:.1f}" stroke="#111827" stroke-width="2"/>',
              text(x, y1+24, label, 13), text(x, yy-10, f"{mean:.2f} ± {sd:.2f}", 12)]
    p += [text(45, 235, "Depth (m)", 13, transform='transform="rotate(-90 45 235)"'),
          text(W/2, 435, "The M2 mask selects 437,760,000 pixels; DA2 outputs were not calibrated to M2.", 12)]

    # Panel 2: RMSE diagnostic values. Corrections are visually separated by captions.
    yy0, yy1 = 500, 820
    max_rmse = 7.5
    ry = lambda v: yy1 - (v/max_rmse)*(yy1-yy0)
    p += [text(W/2, 470, "RMSE before and after diagnostic calibration (m)", 16)]
    for tick in (0, 1, 2, 3, 4, 5, 6, 7):
        yy=ry(tick)
        p += [f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e7eb"/>', text(x0-12, yy+5, tick, 12, "end")]
    p += [f'<line x1="{x0}" y1="{yy0}" x2="{x0}" y2="{yy1}" stroke="#374151"/>', f'<line x1="{x0}" y1="{yy1}" x2="{x1}" y2="{yy1}" stroke="#374151"/>']
    labels=["Raw", "Bias removed\n(same data)", "Affine fit\n(same data)", "5-block offset\nholdout", "5-block affine\nholdout"]
    vals={
        "C0 epoch20 + P0":[c0["rmse_m"],c0["bias_only_same_pixel_diagnostic_rmse_m"],c0["pooled_affine_diagnostic_prediction_equals_intercept_plus_slope_M2"]["same_pixel_fit_rmse_m"],c0["five_block_contiguous_image_cv"]["pooled_held_out_bias_only_rmse_m"],c0["five_block_contiguous_image_cv"]["pooled_held_out_affine_rmse_m"]],
        "E3 epoch5 + B3":[e3["rmse_m"],e3["bias_only_same_pixel_diagnostic_rmse_m"],e3["pooled_affine_diagnostic_prediction_equals_intercept_plus_slope_M2"]["same_pixel_fit_rmse_m"],e3["five_block_contiguous_image_cv"]["pooled_held_out_bias_only_rmse_m"],e3["five_block_contiguous_image_cv"]["pooled_held_out_affine_rmse_m"]],
    }
    cat_x=[190,380,570,760,950]
    for si,(name,vs) in enumerate(vals.items()):
        col=COLORS[name]
        pts=[]
        for i,v in enumerate(vs):
            x=cat_x[i]+(-10 if si==0 else 10)
            yy=ry(v); pts.append(f"{x},{yy:.1f}")
            p.append(f'<circle cx="{x}" cy="{yy:.1f}" r="6" fill="{col}"/>')
            p.append(text(x, yy-9, f"{v:.2f}", 11))
        p.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2"/>')
        lx=790+si*160
        p += [f'<line x1="{lx}" y1="490" x2="{lx+24}" y2="490" stroke="{col}" stroke-width="3"/>',text(lx+30,495,name,12,"start")]
    for x,lbl in zip(cat_x,labels):
        parts=lbl.split("\n")
        p.append(text(x, yy1+20, parts[0], 11))
        if len(parts)>1:p.append(text(x, yy1+35, parts[1], 10, fill="#6b7280"))
    p += [text(W/2, 880, "All corrected RMSE values are diagnostics against the same M2 reference; they do not replace formal uncorrected metrics.", 12), '</svg>']
    out.write_text("\n".join(p), encoding="utf-8")


def write_image_mean_histogram(data, out):
    hist = data["anonymous_image_mean_histograms_equal_weight_per_image"]
    bins = hist["C0-epoch20-P0"]["prediction_count_per_bin"]
    m2counts = hist["C0-epoch20-P0"]["M2_count_per_bin"]
    c0counts = hist["C0-epoch20-P0"]["prediction_count_per_bin"]
    e3counts = hist["E3-epoch5-B3"]["prediction_count_per_bin"]
    W,H=1100,560; x0,x1,y0,y1=90,1045,70,440
    maxc=max(max(m2counts),max(c0counts),max(e3counts),1)
    xx=lambda v:x0+(v/20)*(x1-x0)
    yy=lambda c:y1-(c/maxc)*(y1-y0)
    p=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="560" viewBox="0 0 1100 560">',
       '<title>Anonymous distribution of per-image masked mean depth</title>',
       '<desc>Histogram of each image mean on the common M2-valid mask, with each of 105 images equally weighted.</desc>',
       '<rect width="1100" height="560" fill="white"/>',text(W/2,32,"Per-image mean depth distribution (105 images, equal image weight)",20),
       text(W/2,54,"Each mean uses that image’s shared M2-valid pixels; histogram bins are 0.25 m",12,fill="#4b5563")]
    for tick in range(0,maxc+1,max(1,(maxc+4)//5)):
        y=yy(tick);p += [f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e5e7eb"/>',text(x0-12,y+4,tick,11,"end")]
    p += [f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#374151"/>',f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#374151"/>']
    for tick in range(0,21,2):
        x=xx(tick);p += [f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y1+5}" stroke="#374151"/>',text(x,y1+22,tick,11)]
    bw=(x1-x0)/80
    for counts,color in ((m2counts,COLORS["M2"]),(c0counts,COLORS["C0 epoch20 + P0"]),(e3counts,COLORS["E3 epoch5 + B3"])):
        for i,count in enumerate(counts):
            if count:
                y=yy(count);p.append(f'<rect x="{x0+i*bw:.2f}" y="{y:.1f}" width="{bw:.2f}" height="{y1-y:.1f}" fill="{color}" opacity="0.72"/>')
    for i,(name,color) in enumerate(COLORS.items()):
        lx=170+i*270
        p += [f'<rect x="{lx}" y="490" width="16" height="16" fill="{color}"/>',text(lx+24,503,name,12,"start")]
    p += [text(35,260,"Image count",12,transform='transform="rotate(-90 35 260)"'),text(W/2,535,"Mean depth on common mask (m)",13),'</svg>']
    out.write_text("\n".join(p),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("summary_json",type=Path); ap.add_argument("output_dir",type=Path); args=ap.parse_args()
    data=json.loads(args.summary_json.read_text(encoding="utf-8"));args.output_dir.mkdir(parents=True,exist_ok=True)
    write_aggregate(data,args.output_dir/"aggregate_depth_diagnostics.svg")
    write_image_mean_histogram(data,args.output_dir/"image_mean_distribution.svg")


if __name__ == "__main__": main()

