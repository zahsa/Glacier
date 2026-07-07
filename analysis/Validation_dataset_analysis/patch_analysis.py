"""
Evaluate 7 snow/ice masks over 5 test scenes and produce:
  1. index_metrics.csv — per-scene per-mask TP/FP/FN/Recall/Precision/F1
  2. One PNG collage per scene under figures_output/, containing:
       RGB | Ground Truth | NDSI | ANDSI | AGEI
       NDSI+ANDSI | NDSI+AGEI | ANDSI+AGEI | NDSI+ANDSI+AGEI
     Each mask panel is a TN/FP/FN/TP confusion grid with F1 in the title.

Mask definitions
----------------
Thresholds (for the solo binary masks):
    NDSI  > 0.4
    ANDSI > 0.4
    AGEI  > 1.8

Continuous forms — all three indices normalized linearly to [0, 1]:
    ndsi_cont  = clip((NDSI  - 0.2) / 0.4, 0, 1)
    andsi_cont = clip((ANDSI - 0.2) / 0.6, 0, 1)
    agei_cont  = clip((AGEI  - 1.6) / 0.6, 0, 1)

Combined masks — weighted-sum fusion, threshold >= 0.5:
    NDSI+ANDSI       : 0.6*ndsi_cont + 0.4*andsi_cont >= 0.5
    NDSI+AGEI        : 0.5*ndsi_cont + 0.5*agei_cont  >= 0.5
    ANDSI+AGEI       : 0.6*agei_cont + 0.4*andsi_cont >= 0.5
    NDSI+ANDSI+AGEI  : (ndsi_cont + andsi_cont + agei_cont) / 3 >= 0.5
"""

import os, glob, csv, numpy as np, netCDF4 as nc
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from collections import defaultdict

# ============================ CONFIG ============================
FOLDER  = 'nc_files'
GT_VAR  = 'mask_crt_g'
OUT_CSV = 'index_metrics.csv'
OUT_DIR = 'figures_output'
os.makedirs(OUT_DIR, exist_ok=True)

# Solo thresholds
T_NDSI  = 0.4
T_ANDSI = 0.4
T_AGEI  = 1.8

# Continuous-form normalization bounds
NDSI_LO,  NDSI_HI  = 0.2, 0.6
ANDSI_LO, ANDSI_HI = 0.2, 0.8
AGEI_LO,  AGEI_HI  = 1.6, 2.2

# Weighted-sum weights (0.6 primary index, 0.4 ANDSI helper)
W_INDEX = 0.6
W_ANDSI = 0.4

# TN=black, FP=red, FN=blue, TP=green
COLOR_MAP_LIST = ['black', 'red', 'blue', '#00ff00']

SCENES = {
    'Snow':      'g_1231_patch_5_xc_256_yc_320.nc',
    'Low Snow':  'g_0639_patch_3_xc_147_yc_128.nc',
    'Debris':    'g_1743_patch_7_xc_224_yc_224.nc',
    'Shadow':    'g_3131_patch_0_xc_448_yc_128.nc',
}

MASK_NAMES = ['NDSI', 'ANDSI', 'AGEI',
              'NDSI+ANDSI', 'NDSI+AGEI', 'ANDSI+AGEI', 'NDSI+ANDSI+AGEI']
# ================================================================

def find_path(fname):
    p = os.path.join(FOLDER, fname)
    return p if os.path.exists(p) else None

def _metrics(m, truth, valid):
    tp = int((m & truth).sum())
    fp = int((m & ~truth & valid).sum())
    fn = int((~m & truth).sum())
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp + 1e-6)
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return tp, fp, fn, rec, prec, f1

def confusion(mask, truth, valid):
    grid = np.zeros(mask.shape, dtype=int)
    grid[(~mask) & (~truth) & valid] = 0
    grid[mask & (~truth)] = 1
    grid[(~mask) & truth] = 2
    grid[mask & truth]    = 3
    return grid

def load_and_compute(path):
    ds = nc.Dataset(path)
    bd = ds.variables['band_data'][:].astype(float)
    gt = ds.variables[GT_VAR][:].astype(float)
    ds.close()

    b, g, r     = bd[1], bd[2], bd[3]
    nir, s1, s2 = bd[7], bd[11], bd[12]
    valid = np.isfinite(g) & np.isfinite(s1) & np.isfinite(s2) & np.isfinite(nir) & ((g + r) > 0)
    rgb = np.clip(np.dstack([r, g, b]) / 3000.0, 0, 1)
    rgb[~valid] = 1.0

    np.seterr(divide='ignore', invalid='ignore')
    ndsi  = (g - s1) / (g + s1)
    csi   = nir / s2
    andsi = (csi * ndsi - 1) / (csi * ndsi + 1)
    agei  = (0.5 * r + 0.5 * nir) / s1

    # Continuous forms
    ndsi_cont  = np.clip((ndsi  - NDSI_LO)  / (NDSI_HI  - NDSI_LO),  0, 1)
    andsi_cont = np.clip((andsi - ANDSI_LO) / (ANDSI_HI - ANDSI_LO), 0, 1)
    agei_cont  = np.clip((agei  - AGEI_LO)  / (AGEI_HI  - AGEI_LO),  0, 1)

    # Solo binary masks
    m_ndsi  = (ndsi  > T_NDSI)  & valid
    m_andsi = (andsi > T_ANDSI) & valid
    m_agei  = (agei  > T_AGEI)  & valid

    # Combined masks
    m_ndsi_andsi = ((W_INDEX * ndsi_cont + W_ANDSI * andsi_cont) >= 0.5) & valid
    m_andsi_agei = ((W_INDEX * agei_cont + W_ANDSI * andsi_cont) >= 0.5) & valid
    m_ndsi_agei  = ((0.5 * ndsi_cont + 0.5 * agei_cont)          >= 0.5) & valid
    m_triple     = (((ndsi_cont + andsi_cont + agei_cont) / 3.0) >= 0.5) & valid

    masks = {
        'NDSI':            m_ndsi,
        'ANDSI':           m_andsi,
        'AGEI':            m_agei,
        'NDSI+ANDSI':      m_ndsi_andsi,
        'NDSI+AGEI':       m_ndsi_agei,
        'ANDSI+AGEI':      m_andsi_agei,
        'NDSI+ANDSI+AGEI': m_triple,
    }
    truth = (gt > 0) & valid
    return rgb, truth, valid, masks

def make_collage(scene_name, file_name, rgb, truth, valid, masks, metrics, out_path):
    cmap = ListedColormap(COLOR_MAP_LIST)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12.5))
    fig.suptitle(f"{scene_name}  —  {file_name}", fontsize=13, y=0.995)
    ax = axes.ravel()

    ax[0].imshow(rgb)
    ax[0].set_title('RGB', fontsize=11)
    ax[0].axis('off')

    gt_disp = np.zeros_like(truth, dtype=int)
    gt_disp[truth] = 3
    ax[1].imshow(gt_disp, cmap=cmap, vmin=0, vmax=3)
    ax[1].set_title(f'Ground Truth\n({GT_VAR})', fontsize=11)
    ax[1].axis('off')

    for i, name in enumerate(MASK_NAMES, start=2):
        conf = confusion(masks[name], truth, valid)
        ax[i].imshow(conf, cmap=cmap, vmin=0, vmax=3)
        r = metrics[name]
        title = f'{name}\nF1={r["F1"]:.3f}  R={r["Rec"]:.2f}  P={r["Prec"]:.2f}'
        weight = 'bold' if name == 'ANDSI+AGEI' else 'normal'
        ax[i].set_title(title, fontsize=10, fontweight=weight)
        ax[i].axis('off')

    handles = [mpatches.Patch(color=COLOR_MAP_LIST[3], label='TP  (correct snow)'),
               mpatches.Patch(color=COLOR_MAP_LIST[1], label='FP  (false alarm)'),
               mpatches.Patch(color=COLOR_MAP_LIST[2], label='FN  (missed snow)'),
               mpatches.Patch(color=COLOR_MAP_LIST[0], label='TN  (correct background)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.005), fontsize=9)
    plt.tight_layout(rect=[0, 0.035, 1, 0.98])
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)

# ---- resolve paths ----
print("Resolving scene paths:")
paths = {}
for label, fname in SCENES.items():
    p = find_path(fname)
    print(f"  {label:10s} -> {p if p else '!! NOT FOUND'}")
    paths[label] = p

# ---- per-scene metrics + collage ----
rows = []
print("\nComputing masks and building collages:")
for label, p in paths.items():
    if not p:
        rows.append([label, 'NOT FOUND'] + [''] * 7)
        continue
    rgb, truth, valid, masks = load_and_compute(p)

    scene_metrics = {}
    for name in MASK_NAMES:
        tp, fp, fn, rec, prec, f1 = _metrics(masks[name], truth, valid)
        scene_metrics[name] = dict(TP=tp, FP=fp, FN=fn, Rec=rec, Prec=prec, F1=f1)
        rows.append([label, os.path.basename(p), name,
                     tp, fp, fn, round(rec, 4), round(prec, 4), round(f1, 4)])

    safe = label.replace(' ', '_')
    out_png = os.path.join(OUT_DIR, f'{safe}_collage.png')
    make_collage(label, os.path.basename(p), rgb, truth, valid, masks, scene_metrics, out_png)
    print(f"  {label:10s} -> saved {out_png}")

# ---- CSV ----
with open(OUT_CSV, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['Condition', 'File', 'Mask', 'TP', 'FP', 'FN', 'Recall', 'Precision', 'F1'])
    w.writerows(rows)
print(f"\nSaved {OUT_CSV}")

# ---- Per-scene ranking summary ----
print("\n=== Per-scene ranking by F1 ===")
by_scene = defaultdict(list)
for r in rows:
    if r[1] == 'NOT FOUND':
        continue
    by_scene[r[0]].append((r[2], float(r[8])))
for scene, entries in by_scene.items():
    entries.sort(key=lambda x: -x[1])
    print(f"\n  {scene}:")
    for m, f1 in entries:
        marker = '  <-- AGEI+ANDSI' if m == 'ANDSI+AGEI' else ''
        print(f"    {m:<20} F1={f1:.3f}{marker}")

print("\n=== Mean F1 across 5 scenes per mask ===")
avg = defaultdict(list)
for r in rows:
    if r[1] == 'NOT FOUND':
        continue
    avg[r[2]].append(float(r[8]))
means = [(m, sum(v) / len(v)) for m, v in avg.items()]
means.sort(key=lambda x: -x[1])
for m, mn in means:
    marker = '  <-- AGEI+ANDSI' if m == 'ANDSI+AGEI' else ''
    print(f"  {m:<20} mean F1={mn:.3f}{marker}")

print("\nDone.")