# SAR ship detection: script export of notebook/SAR_ship_detection_colab.ipynb (the code that produced results/)
# Run the notebook on Google Colab (T4 GPU); this file mirrors it cell by cell.

# %% [markdown]
# # Ship Detection in Sentinel-1 SAR Imagery with YOLOv8n
# 
# **Pipeline:** SSDD (open SAR ship dataset) → YOLOv8n (COCO-pretrained, fine-tuned) → evaluation on the official SSDD test split → Sentinel-1 IW GRD scene from Google Earth Engine → tiled inference with land masking → georeferenced detections and domain-shift analysis.
# 
# | Step | Section | Output (in `results/`) |
# |---|---|---|
# | 1 | Setup and configuration | — |
# | 2 | Dataset: SSDD download, VOC → YOLO conversion, official split | `dataset_stats.json`, `ssdd_label_check.png`, `ssdd_box_sizes.png` |
# | 3 | Model training (YOLOv8n) | `runs/yolov8n_ssdd/` (curves, weights) |
# | 4 | Evaluation on SSDD test split | `metrics.csv`, PR curve, confusion matrix |
# | 5 | Sentinel-1 acquisition (GEE) | `sentinel1/<product>_VV.tif`, `scene_meta.json` |
# | 6 | Sentinel-1 preprocessing | `s1_preprocessing.png` |
# | 7 | Tiled inference, NMS, land and size filters | `s1_detections.csv`, `s1_detections.geojson` |
# | 8 | Visualisation | `s1_detections_full.png`, `s1_detections_zoom.png` |
# | 9 | Evaluation on a hand-labelled Sentinel-1 crop | `s1_crop_metrics.json` |
# | 10 | Domain-shift analysis | `domain_shift.png`, `domain_shift.json` |
# | 11 | Summary and packaging | `summary.json`, deliverables zip |
# 
# **Runtime:** Colab with a T4 GPU (*Runtime → Change runtime type → T4 GPU*). Run all cells top to bottom; training takes roughly 20–30 minutes.

# %% [markdown]
# ## 1. Setup and configuration

# %% [cell 2]
# Pinned versions so the results are reproducible. rasterio ships its own GDAL; no system GDAL build is needed.
# %pip install -q ultralytics==8.4.67 rasterio earthengine-api gdown scikit-image py7zr

# %% [cell 3]
# ============================================================
# CONFIGURATION: everything you might change lives here
# ============================================================
import os, sys, json, random, shutil, time, re
from pathlib import Path
import numpy as np

IN_COLAB = 'google.colab' in sys.modules

# --- Paths ---
BASE_DIR     = Path('/content/sar_detection') if IN_COLAB else Path.cwd() / 'sar_detection'
DRIVE_DIR    = Path('/content/drive/MyDrive/SAR_Ship_Data')        # Google Drive folder for inputs/outputs
DATA_DIR     = BASE_DIR / 'data'
SSDD_RAW_DIR = DATA_DIR / 'SSDD_raw'          # extracted original SSDD
YOLO_DIR     = DATA_DIR / 'ssdd_yolo'         # converted YOLO-format dataset
RUNS_DIR     = BASE_DIR / 'runs'
RESULTS_DIR  = BASE_DIR / 'results'
SENTINEL_DIR = BASE_DIR / 'sentinel1'

# --- SSDD source ---
# Official SSDD release (Zhang et al., Remote Sensing 2021): https://github.com/TianwenZhang0825/Official-SSDD
SSDD_GDRIVE_ID      = '1glNJUGotrbEyk43twwB9556AdngJsynZ'   # official Google Drive file
SSDD_LOCAL_ARCHIVE  = DRIVE_DIR / 'SSDD.zip'                 # used first if present (zip / rar / 7z)
VAL_FRACTION        = 0.10                                   # carved out of the official training split

# --- Training ---
SEED        = 0
EPOCHS      = 100
IMGSZ       = 640
BATCH       = 16
WORKERS     = 2 if IN_COLAB else 0
PRETRAINED  = 'yolov8n.pt'          # COCO-pretrained YOLOv8n
RUN_NAME    = 'yolov8n_ssdd'

# --- Sentinel-1 acquisition (Google Earth Engine) ---
GEE_PROJECT = 'your-gee-project'                    # your Google Earth Engine cloud project ID
ROI         = [104.05, 1.15, 104.20, 1.35]          # [min_lon, min_lat, max_lon, max_lat], Singapore Strait (east)
DATE_RANGE  = ('2023-10-01', '2023-12-31')
# None = export a fresh scene whose footprint fully covers ROI (recommended: the old export is 78% empty).
# To reuse the old export instead: EXISTING_SCENE = DRIVE_DIR / 'Sentinel1_Singapore_Strait_VV.tif'
EXISTING_SCENE      = None
EXISTING_PRODUCT_ID = 'S1A_IW_GRDH_1SDV_20231001T111746_20231001T111811_050570_061778_D1CA'

# --- Sentinel-1 inference ---
WEIGHTS_FOR_INFERENCE = None   # None = use best.pt from the training run above
PIXEL_SPACING_M  = 10.0        # Sentinel-1 IW GRDH pixel spacing
TILE             = 320         # tile size in Sentinel-1 pixels (3.2 km); the model upsamples it to IMGSZ (2x)
TILE_OVERLAP     = 64          # > longest ship (45 px), so every ship lies wholly inside at least one tile
MIN_VALID_FRAC   = 0.30        # skip tiles that are mostly outside the swath
CONF_THRESH      = 0.25
NMS_IOU          = 0.30
MAX_SHIP_LEN_M   = 450         # longer detections are jetties/breakwaters, not ships
LAND_BUFFER_PX   = 8           # dilate land mask by 80 m to catch quays and piers

# --- Reproducibility ---
random.seed(SEED); np.random.seed(SEED)
for d in [DATA_DIR, SSDD_RAW_DIR, YOLO_DIR, RUNS_DIR, RESULTS_DIR, SENTINEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)

import torch, ultralytics
DEVICE = 0 if torch.cuda.is_available() else 'cpu'
print(f"Colab: {IN_COLAB} | device: {DEVICE} | torch {torch.__version__} | ultralytics {ultralytics.__version__}")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# %% [markdown]
# ## 2. Dataset: SSDD
# 
# **Why SSDD.** SSDD is the standard public benchmark for SAR ship detection. Its official release contains 1,160 SAR images with 2,587 annotated ship boxes from RadarSat-2, TerraSAR-X **and Sentinel-1** (1–15 m resolution, HH/VV/VH/HV). Including Sentinel-1 imagery narrows the domain gap to our inference scene. Its official release fixes the train/test split, which makes results comparable with the literature: images whose file number ends in **1 or 9** form the test set (928 train / 232 test). We carve a further 10% validation set out of the training split (seeded) for model selection, so the test set is touched only once, for the final numbers.
# 
# **Preprocessing.** The VOC XML annotations are parsed into YOLO format (class, normalised centre, width, height). Image dimensions come from the image file, not the XML. Images are kept in their original 8-bit format without re-encoding. Normalisation to [0, 1] and letterbox resizing to 640 px happen inside the Ultralytics data loader. Augmentation is configured in Section 3.

# %% [cell 5]
# ============================================================
# 2a. Download and extract SSDD
# ============================================================
import zipfile, subprocess

def _archive_type(p):
    head = open(p, 'rb').read(8)
    if head.startswith(b'PK'):        return 'zip'
    if head.startswith(b'Rar!'):      return 'rar'
    if head.startswith(b'7z\xbc\xaf'): return '7z'
    return 'unknown'

def extract(archive, dest):
    kind = _archive_type(archive)
    print(f"Extracting {archive.name} ({kind}) ...")
    if kind == 'zip':
        with zipfile.ZipFile(archive) as z: z.extractall(dest)
    elif kind == '7z':
        import py7zr
        with py7zr.SevenZipFile(archive) as z: z.extractall(dest)
    elif kind == 'rar':
        subprocess.run(['apt-get', '-qq', 'install', '-y', 'unrar'], check=False)
        subprocess.run(['unrar', 'x', '-o+', str(archive), str(dest) + '/'], check=True)
    else:
        raise ValueError(f"Unrecognised archive format: {archive}")

already = any(SSDD_RAW_DIR.rglob('*.xml'))
if already:
    print("SSDD already extracted:", SSDD_RAW_DIR)
else:
    archive = None
    if Path(SSDD_LOCAL_ARCHIVE).exists():
        archive = Path(SSDD_LOCAL_ARCHIVE)
    else:
        import gdown
        archive = DATA_DIR / 'SSDD_download'
        try:
            gdown.download(id=SSDD_GDRIVE_ID, output=str(archive), quiet=False)
        except Exception as e:
            raise RuntimeError(
                "Automatic SSDD download failed (Google Drive quota or link change).\n"
                "Download SSDD manually from https://github.com/TianwenZhang0825/Official-SSDD, "
                f"put the archive at {SSDD_LOCAL_ARCHIVE} and re-run this cell.") from e
    extract(archive, SSDD_RAW_DIR)
    # nested archives (some releases zip each sub-folder)
    for inner in list(SSDD_RAW_DIR.rglob('*.zip')) + list(SSDD_RAW_DIR.rglob('*.rar')) + list(SSDD_RAW_DIR.rglob('*.7z')):
        extract(inner, inner.parent)

n_xml = len(list(SSDD_RAW_DIR.rglob('*.xml')))
print(f"XML files found: {n_xml}")
assert n_xml > 0, "No annotations found - check the archive contents."

# %% [cell 6]
# ============================================================
# 2b. Parse VOC XML -> YOLO, official split + seeded validation split
# ============================================================
import xml.etree.ElementTree as ET
from PIL import Image

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

def parse_voc(xml_path):
    # Return list of axis-aligned boxes [xmin, ymin, xmax, ymax]; None if the file has no <bndbox> (e.g. rotated-box XML).
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.iter('object'):
        bb = obj.find('bndbox')
        if bb is None:
            continue
        boxes.append([float(bb.find(k).text) for k in ('xmin', 'ymin', 'xmax', 'ymax')])
    has_bndbox = root.find('.//bndbox') is not None
    return boxes if has_bndbox else None

# Prefer the horizontal-box (BBox) annotations when the release ships several annotation styles
def _priority(p):
    s = str(p).lower()
    return (0 if 'bbox' in s else 1, 0 if 'voc' in s else 1, len(s))

ann = {}   # stem -> (xml_path, boxes)
for x in sorted(SSDD_RAW_DIR.rglob('*.xml'), key=_priority):
    boxes = parse_voc(x)
    if boxes is None or x.stem in ann:
        continue
    ann[x.stem] = (x, boxes)

images = {}
for p in sorted(SSDD_RAW_DIR.rglob('*'), key=_priority):
    if p.suffix.lower() in IMG_EXT and p.stem in ann and p.stem not in images:
        images[p.stem] = p

stems = sorted(s for s in ann if s in images)
print(f"Annotated images: {len(ann)} | with image file: {len(stems)}")

def official_split(stem, xml_path):
    digits = re.sub(r'\D', '', stem)
    if digits:                                   # official SSDD rule
        return 'test' if digits[-1] in '19' else 'train'
    return 'test' if 'test' in str(xml_path).lower() else 'train'

split_of = {s: official_split(s, ann[s][0]) for s in stems}
train_stems = [s for s in stems if split_of[s] == 'train']
rng = random.Random(SEED)
val_stems = set(rng.sample(train_stems, max(1, round(VAL_FRACTION * len(train_stems)))))
for s in val_stems:
    split_of[s] = 'val'

if YOLO_DIR.exists():
    shutil.rmtree(YOLO_DIR)
stats = {k: {'images': 0, 'ships': 0} for k in ('train', 'val', 'test')}
box_long_px, box_short_px = [], []
for s in stems:
    split = split_of[s]
    (YOLO_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
    (YOLO_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)
    src = images[s]
    W, H = Image.open(src).size
    lines = []
    for x1, y1, x2, y2 in ann[s][1]:
        x1, x2 = sorted((max(0, x1), min(W, x2)))
        y1, y2 = sorted((max(0, y1), min(H, y2)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        if split == 'train':
            box_long_px.append(max(x2 - x1, y2 - y1)); box_short_px.append(min(x2 - x1, y2 - y1))
    shutil.copy(src, YOLO_DIR / 'images' / split / src.name)
    (YOLO_DIR / 'labels' / split / f"{src.stem}.txt").write_text('\n'.join(lines))
    stats[split]['images'] += 1
    stats[split]['ships'] += len(lines)

DATA_YAML = YOLO_DIR / 'ssdd.yaml'
DATA_YAML.write_text(
    f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: ship\n")

stats['box_long_px_percentiles'] = dict(zip(['p10', 'p50', 'p90'], np.percentile(box_long_px, [10, 50, 90]).round(1).tolist()))
(RESULTS_DIR / 'dataset_stats.json').write_text(json.dumps(stats, indent=2))
print(json.dumps(stats, indent=2))

# %% [cell 7]
# ============================================================
# 2c. Visual label check + box-size distribution
#     (always look at labels before training: this is how label bugs are caught)
# ============================================================
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def show_labelled(ax, img_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    ax.imshow(img, cmap='gray')
    lbl = img_path.parent.parent.parent / 'labels' / img_path.parent.name / f"{img_path.stem}.txt"
    for line in lbl.read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        ax.add_patch(patches.Rectangle(((cx - w / 2) * W, (cy - h / 2) * H), w * W, h * H,
                                       lw=1.5, ec='lime', fc='none'))
    ax.set_title(img_path.name, fontsize=8); ax.axis('off')

sample = rng.sample(sorted((YOLO_DIR / 'images' / 'train').iterdir()), min(12, stats['train']['images']))
fig, axes = plt.subplots(2, 6, figsize=(20, 7))
for ax in axes.flat: ax.axis('off')
for ax, p in zip(axes.flat, sample): show_labelled(ax, p)
fig.suptitle('SSDD training images with converted YOLO labels', fontsize=13)
plt.tight_layout(); plt.savefig(RESULTS_DIR / 'ssdd_label_check.png', dpi=120); plt.show()

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(box_long_px, bins=40, color='#2a6fdb')
ax.set_xlabel('Ship box long side (pixels, original image)'); ax.set_ylabel('Count')
ax.set_title('SSDD training ships: size distribution')
plt.tight_layout(); plt.savefig(RESULTS_DIR / 'ssdd_box_sizes.png', dpi=120); plt.show()

# %% [markdown]
# ## 3. Model and training
# 
# **Architecture: YOLOv8n** (Ultralytics), 3.0 M parameters for one class.
# - **Backbone:** CSP-Darknet with C2f blocks and an SPPF (spatial pyramid pooling, fast) layer.
# - **Neck:** PAN-FPN, which fuses features top-down and bottom-up.
# - **Head:** decoupled and anchor-free, predicting at strides 8, 16 and 32 (P3–P5). The stride-8 level matters for small ships.
# - **Loss:** CIoU + DFL for boxes and BCE for class.
# 
# **Why this model.** It is a single-stage detector with an anchor-free head, so no anchor tuning is needed for elongated ships. It trains in about 30 minutes on a free T4 and is a widely used baseline on SSDD.
# 
# **Training strategy.** Fine-tune from **COCO-pretrained weights**: with only about 830 training images, pretrained low-level filters converge faster and generalise better than random initialisation. The best checkpoint is picked on the validation split by mAP50-95, and the test split is used once, in Section 4.
# 
# | Hyperparameter | Value | Reason |
# |---|---|---|
# | Image size | 640 | SSDD images are about 500 px; 640 keeps small ships above the stride-8 grid |
# | Epochs / patience | 100 / 30 | Early stopping on validation mAP |
# | Batch | 16 | Fits T4 memory |
# | Optimizer | SGD, lr0 0.01, momentum 0.937, weight decay 5e-4 | Ultralytics defaults for fine-tuning |
# | LR schedule | Linear decay to lr0 × 0.01, 3 warm-up epochs | Default (`cos_lr=False`) |
# | Flips | Horizontal 0.5, vertical 0.5 | Overhead SAR has no preferred orientation |
# | HSV | hue 0, saturation 0, value 0.4 | Grayscale data: only brightness jitter is meaningful |
# | Mosaic / mixup / close_mosaic | 1.0 / 0.1 / 10 | Mosaic adds scale and context diversity; switched off for the last 10 epochs |
# | Translate / scale | 0.1 / 0.5 | Scale jitter covers SSDD's 1–15 m range |
# | Seed / deterministic | 0 / True | Reproducibility |

# %% [cell 9]
# ============================================================
# 3. Train YOLOv8n on SSDD
# ============================================================
from ultralytics import YOLO, settings
settings.update({'wandb': False})            # avoids the W&B project-name crash; no os.chdir workaround needed

model = YOLO(PRETRAINED)                     # COCO-pretrained weights are actually loaded here
train_results = model.train(
    data=str(DATA_YAML), epochs=EPOCHS, patience=30, imgsz=IMGSZ, batch=BATCH,
    optimizer='SGD', lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=5e-4,
    warmup_epochs=3, cos_lr=False,
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
    fliplr=0.5, flipud=0.5, mosaic=1.0, mixup=0.1, close_mosaic=10,
    seed=SEED, deterministic=True, device=DEVICE, workers=WORKERS,
    project=str(RUNS_DIR), name=RUN_NAME, exist_ok=True, plots=True)

RUN_DIR = Path(model.trainer.save_dir)
BEST_PT = RUN_DIR / 'weights' / 'best.pt'
print("Run directory:", RUN_DIR)
print("Best weights :", BEST_PT)

# %% [markdown]
# ## 4. Evaluation on the SSDD test split
# 
# Precision and recall are reported at the confidence threshold that maximises F1. mAP50 and mAP50-95 come from the full PR curve, so validation runs at `conf=0.001`; a higher threshold would truncate the curve and understate mAP.

# %% [cell 11]
# ============================================================
# 4. Validation and test metrics
# ============================================================
import csv
best = YOLO(str(BEST_PT))
rows = []
for split in ('val', 'test'):
    m = best.val(data=str(DATA_YAML), split=split, imgsz=IMGSZ, batch=BATCH, conf=0.001, iou=0.7,
                 device=DEVICE, plots=True, project=str(RUNS_DIR), name=f'eval_{split}', exist_ok=True)
    p, r = float(m.box.mp), float(m.box.mr)
    rows.append({'split': split, 'images': stats[split]['images'], 'ships': stats[split]['ships'],
                 'precision': round(p, 4), 'recall': round(r, 4),
                 'f1': round(2 * p * r / (p + r + 1e-9), 4),
                 'mAP50': round(float(m.box.map50), 4), 'mAP50_95': round(float(m.box.map), 4)})
with open(RESULTS_DIR / 'metrics.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
TEST_METRICS = rows[-1]

# %% [markdown]
# ## 5. Sentinel-1 data acquisition (Google Earth Engine)
# 
# **Source:** GEE collection `COPERNICUS/S1_GRD`: Sentinel-1 IW GRD-HR, 10 m pixel spacing (about 20×22 m resolution), VV polarisation. GEE has already applied orbit correction, GRD border-noise removal, thermal-noise removal, radiometric calibration to σ⁰ and Range-Doppler terrain correction, and converted values to **dB**. We therefore do **not** re-apply these steps.
# 
# **Scene selection.** The image's footprint must **contain** the whole ROI, so the export has no empty swath edge. The earliest such image in the date range is chosen, and its metadata (product ID, time, orbit, pass) is saved to `scene_meta.json`.
# 
# **Area.** The eastern Singapore Strait is one of the busiest anchorages in the world, with coastline and port structures close by. That makes it a realistic test for ship detection near land.

# %% [cell 13]
# ============================================================
# 5. Export (or reuse) the Sentinel-1 scene and record its provenance
# ============================================================
def parse_s1_name(pid):
    # S1A_IW_GRDH_1SDV_20231001T111746_20231001T111811_050570_061778_D1CA
    p = pid.split('_')
    return {'product_id': pid, 'platform': f"Sentinel-1{p[0][-1]}", 'mode': p[1],
            'product_type': p[2][:3], 'resolution_class': p[2][3:], 'polarisation_code': p[3][2:],
            'start_utc': f"{p[4][:4]}-{p[4][4:6]}-{p[4][6:8]}T{p[4][9:11]}:{p[4][11:13]}:{p[4][13:15]}Z",
            'absolute_orbit': int(p[6])}

META_PATH = SENTINEL_DIR / 'scene_meta.json'
if EXISTING_SCENE is not None and Path(EXISTING_SCENE).exists():
    meta = parse_s1_name(EXISTING_PRODUCT_ID)
    meta.update({'source': 'Google Earth Engine COPERNICUS/S1_GRD', 'band': 'VV (dB)'})
    SCENE_TIF = SENTINEL_DIR / f"{meta['product_id']}_VV.tif"
    shutil.copy(EXISTING_SCENE, SCENE_TIF)
    print("Reusing existing export:", EXISTING_SCENE)
else:
    import ee
    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception:
        ee.Authenticate(); ee.Initialize(project=GEE_PROJECT)
    roi = ee.Geometry.Rectangle(ROI)
    coll = (ee.ImageCollection('COPERNICUS/S1_GRD')
            .filterBounds(roi).filterDate(*DATE_RANGE)
            .filter(ee.Filter.eq('instrumentMode', 'IW'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV')))
    full = coll.filter(ee.Filter.contains('.geo', roi))          # footprint must cover the whole ROI
    n_full, n_any = full.size().getInfo(), coll.size().getInfo()
    print(f"Images intersecting ROI: {n_any} | fully covering ROI: {n_full}")
    assert n_any > 0, "No Sentinel-1 IW VV image in DATE_RANGE over ROI - widen DATE_RANGE."
    if n_full == 0:
        print("WARNING: no image covers the whole ROI; using a partial one (expect NaN areas). Consider shrinking ROI.")
    img = ee.Image((full if n_full else coll).sort('system:time_start').first())
    info = ee.Dictionary({
        'product_id': img.get('system:index'),
        'pass': img.get('orbitProperties_pass'),
        'relative_orbit': img.get('relativeOrbitNumber_start'),
        'coverage_of_roi': img.geometry().intersection(roi, 1).area(1).divide(roi.area(1)),
    }).getInfo()
    meta = parse_s1_name(info['product_id'])
    meta.update(info); meta.update({'source': 'Google Earth Engine COPERNICUS/S1_GRD', 'band': 'VV (dB)'})
    prefix = f"{meta['product_id']}_VV"
    task = ee.batch.Export.image.toDrive(image=img.select('VV').toFloat().clip(roi), description=prefix[:100],
                                         folder=DRIVE_DIR.name, fileNamePrefix=prefix, region=roi,
                                         scale=PIXEL_SPACING_M, fileFormat='GeoTIFF', maxPixels=1e10)
    task.start(); print("Export started:", prefix)
    while task.active():
        time.sleep(20); print("  export state:", task.status()['state'])
    assert task.status()['state'] == 'COMPLETED', task.status()
    drive_file = DRIVE_DIR / f"{prefix}.tif"
    for _ in range(60):                                        # Drive sync can lag a few minutes
        if drive_file.exists(): break
        time.sleep(10)
    SCENE_TIF = SENTINEL_DIR / f"{prefix}.tif"
    shutil.copy(drive_file, SCENE_TIF)

META_PATH.write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
print("Scene file:", SCENE_TIF)

# %% [markdown]
# ## 6. Sentinel-1 preprocessing
# 
# 1. **Read σ⁰ (dB), mask no-data.** Pixels outside the swath are NaN. They are excluded from all statistics and never fed to the model as signal.
# 2. **Land mask.** The data is block-averaged to 40 m (in linear power), median-filtered over 600 m, and thresholded with Otsu. Land and port areas have a high, textured backscatter level, while ships are too small to move a 600 m median. The mask is dilated by 80 m to catch quays.
# 3. **Intensity mapping matched to the training data.** SSDD images are 8-bit. Sentinel-1 dB values are mapped linearly so that the scene's **sea median** lands on SSDD's median grey level and its **99.95th sea percentile** maps to 255. This one documented rule replaces the earlier `log10` + CLAHE, which the model never saw in training.
# 4. **Tiling.** Tiles are 320×320 px (3.2 km) with 64 px overlap. The model upsamples each tile to 640 (2×), which puts 50–300 m ships (5–30 px at 10 m) in the same pixel-size range as SSDD ships.

# %% [cell 15]
# ============================================================
# 6. Load scene, land mask, intensity mapping
# ============================================================
import rasterio
from rasterio.warp import transform as warp_transform
from scipy import ndimage
from skimage.filters import threshold_otsu

with rasterio.open(SCENE_TIF) as src:
    s1_db = src.read(1).astype(np.float32)
    S1_TRANSFORM, S1_CRS = src.transform, src.crs
H, W = s1_db.shape
valid = np.isfinite(s1_db)
print(f"Scene {W}x{H} px, CRS {S1_CRS}, valid pixels {valid.mean():.1%}")

# --- land mask (computed at 40 m, then upsampled) ---
f = 4
h4, w4 = H // f, W // f
lin = np.where(valid, 10 ** (s1_db / 10), np.nan)[:h4 * f, :w4 * f].reshape(h4, f, w4, f)
import warnings
with warnings.catch_warnings(), np.errstate(all='ignore'):
    warnings.simplefilter('ignore', RuntimeWarning)            # all-NaN blocks outside the swath
    coarse = 10 * np.log10(np.nanmean(lin, axis=(1, 3)))
cv_ok = np.isfinite(coarse)
med = ndimage.median_filter(np.where(cv_ok, coarse, np.nanmedian(coarse)), size=15)
LAND_THRESH_DB = float(threshold_otsu(med[cv_ok]))
land_c = ndimage.binary_fill_holes(ndimage.binary_opening(med > LAND_THRESH_DB) & cv_ok)
land = np.zeros((H, W), bool)
land[:h4 * f, :w4 * f] = np.kron(land_c, np.ones((f, f), bool))
land = ndimage.binary_dilation(land, iterations=LAND_BUFFER_PX) & valid
sea = valid & ~land
print(f"Land threshold {LAND_THRESH_DB:.1f} dB | land {land.sum() / valid.sum():.1%} of valid pixels")

# --- intensity mapping matched to SSDD ---
ssdd_train_imgs = sorted((YOLO_DIR / 'images' / 'train').iterdir())
ssdd_pix = np.concatenate([cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).ravel()[::7]
                           for p in rng.sample(ssdd_train_imgs, min(200, len(ssdd_train_imgs)))])
SSDD_MEDIAN_GRAY = float(np.median(ssdd_pix))
SEA_MED_DB, SEA_HI_DB = np.percentile(s1_db[sea], [50, 99.95]).astype(float)
gain = (255.0 - SSDD_MEDIAN_GRAY) / (SEA_HI_DB - SEA_MED_DB)

def db_to_gray(db):
    g = SSDD_MEDIAN_GRAY + (db - SEA_MED_DB) * gain
    return np.clip(np.nan_to_num(g, nan=SSDD_MEDIAN_GRAY), 0, 255).astype(np.uint8)

s1_gray = db_to_gray(s1_db)
s1_gray[~valid] = int(SSDD_MEDIAN_GRAY)   # neutral fill: no artificial bright/dark edge at the swath border
print(f"Mapping: {SEA_MED_DB:.1f} dB -> {SSDD_MEDIAN_GRAY:.0f} (SSDD median grey), {SEA_HI_DB:.1f} dB -> 255")

cols = np.where(valid.any(0))[0]; C0, C1 = int(cols.min()), int(cols.max()) + 1   # crop display to the swath
fig, axes = plt.subplots(1, 3, figsize=(18, 8))
axes[0].imshow(np.where(valid, s1_db, np.nan)[:, C0:C1], cmap='gray', vmin=-25, vmax=0); axes[0].set_title('σ⁰ VV (dB)')
axes[1].imshow(s1_gray[:, C0:C1], cmap='gray', vmin=0, vmax=255); axes[1].set_title('Mapped to SSDD intensity (model input)')
ov = np.dstack([s1_gray] * 3)[:, C0:C1].copy(); ov[land[:, C0:C1], 0] = 255
axes[2].imshow(ov); axes[2].set_title('Land mask (red)')
for a in axes: a.axis('off')
fig.suptitle(f"{meta['product_id']}", fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.96)); plt.savefig(RESULTS_DIR / 's1_preprocessing.png', dpi=110); plt.show()

# %% [markdown]
# ## 7. Tiled inference on the Sentinel-1 scene
# 
# For each tile, detections touching an *interior* tile edge are discarded. Because the overlap (64 px) is larger than the longest ship (45 px), every ship is still seen whole in a neighbouring tile, and cut-off half-ships never compete in NMS. Global NMS is then applied with `torchvision.ops.nms` on `[x1, y1, x2, y2]` boxes. Detections are dropped if their centre is on land or outside the swath, or if they are longer than 450 m (jetties and breakwaters).

# %% [cell 17]
# ============================================================
# 7. Inference, global NMS, filters, georeferencing
# ============================================================
import torchvision, csv

infer_weights = Path(WEIGHTS_FOR_INFERENCE) if WEIGHTS_FOR_INFERENCE else BEST_PT
assert infer_weights.exists(), f"Weights not found: {infer_weights}"   # no silent fallback to a COCO model
det_model = YOLO(str(infer_weights))

def tile_origins(n, tile, overlap):
    step = tile - overlap
    starts = list(range(0, max(n - tile, 0) + 1, step))
    if starts[-1] + tile < n: starts.append(n - tile)
    return starts

tiles = [(y0, x0) for y0 in tile_origins(H, TILE, TILE_OVERLAP) for x0 in tile_origins(W, TILE, TILE_OVERLAP)
         if valid[y0:y0 + TILE, x0:x0 + TILE].mean() >= MIN_VALID_FRAC]
print(f"Tiles to process: {len(tiles)}")

raw = []   # x1, y1, x2, y2, conf (scene pixels)
EDGE = 2
for i in range(0, len(tiles), 32):
    batch = tiles[i:i + 32]
    arrs = [np.dstack([s1_gray[y0:y0 + TILE, x0:x0 + TILE]] * 3) for y0, x0 in batch]
    for (y0, x0), r in zip(batch, det_model.predict(arrs, imgsz=IMGSZ, conf=CONF_THRESH, iou=0.5,
                                                     device=DEVICE, verbose=False)):
        for (x1, y1, x2, y2), c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            touches_inner_edge = ((x1 < EDGE and x0 > 0) or (y1 < EDGE and y0 > 0) or
                                  (x2 > TILE - EDGE and x0 + TILE < W) or (y2 > TILE - EDGE and y0 + TILE < H))
            if not touches_inner_edge:
                raw.append([x1 + x0, y1 + y0, x2 + x0, y2 + y0, c])
raw = np.array(raw, dtype=np.float32).reshape(-1, 5)

keep = torchvision.ops.nms(torch.from_numpy(raw[:, :4]), torch.from_numpy(raw[:, 4]), NMS_IOU).numpy()
dets = raw[keep]
cx = ((dets[:, 0] + dets[:, 2]) / 2).astype(int).clip(0, W - 1)
cy = ((dets[:, 1] + dets[:, 3]) / 2).astype(int).clip(0, H - 1)
long_m = np.maximum(dets[:, 2] - dets[:, 0], dets[:, 3] - dets[:, 1]) * PIXEL_SPACING_M
on_land, no_data, too_long = land[cy, cx], ~valid[cy, cx], long_m > MAX_SHIP_LEN_M
ok = ~on_land & ~no_data & ~too_long
FILTER_COUNTS = {'raw_tile_detections': int(len(raw)), 'after_nms': int(len(dets)),
                 'removed_land': int((on_land & ~no_data).sum()), 'removed_nodata': int(no_data.sum()),
                 'removed_too_long': int((too_long & ~on_land & ~no_data).sum()), 'final_ships': int(ok.sum())}
print(json.dumps(FILTER_COUNTS, indent=2))

ships = dets[ok]; cx, cy = cx[ok], cy[ok]
xs, ys = rasterio.transform.xy(S1_TRANSFORM, cy, cx)
lons, lats = warp_transform(S1_CRS, 'EPSG:4326', list(np.atleast_1d(xs)), list(np.atleast_1d(ys)))

records = []
for k, (b, lon, lat) in enumerate(zip(ships, lons, lats)):
    wpx, hpx = b[2] - b[0], b[3] - b[1]
    records.append({'id': k, 'conf': round(float(b[4]), 3), 'lon': round(lon, 6), 'lat': round(lat, 6),
                    'x1': int(b[0]), 'y1': int(b[1]), 'x2': int(b[2]), 'y2': int(b[3]),
                    'box_long_m': round(float(max(wpx, hpx)) * PIXEL_SPACING_M), 'box_short_m': round(float(min(wpx, hpx)) * PIXEL_SPACING_M)})
with open(RESULTS_DIR / 's1_detections.csv', 'w', newline='') as fcsv:
    wr = csv.DictWriter(fcsv, fieldnames=list(records[0].keys()) if records else ['id']); wr.writeheader(); wr.writerows(records)
geojson = {'type': 'FeatureCollection', 'features': [
    {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [r['lon'], r['lat']]},
     'properties': {k: v for k, v in r.items() if k not in ('lon', 'lat')}} for r in records]}
(RESULTS_DIR / 's1_detections.geojson').write_text(json.dumps(geojson))
print(f"Saved {len(records)} ship detections to s1_detections.csv / .geojson")

# %% [cell 18]
# ============================================================
# 8. Visualisation: full scene + zoomed crops
# ============================================================
def draw(ax, img, boxes, x_off=0, y_off=0, lw=1.2, color='lime'):
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    for b in boxes:
        ax.add_patch(patches.Rectangle((b[0] - x_off, b[1] - y_off), b[2] - b[0], b[3] - b[1],
                                       lw=lw, ec=color, fc='none'))
    ax.axis('off')

title = (f"YOLOv8n (SSDD) on Sentinel-1 | {meta['product_id'][:3]} IW GRDH VV | {meta['start_utc'][:10]} | "
         f"{len(ships)} ships")
fig, ax = plt.subplots(figsize=(10, 12))
draw(ax, s1_gray[:, C0:C1], ships, x_off=C0)
rejected = dets[~ok & ~no_data]
for b in rejected:
    ax.add_patch(patches.Rectangle((b[0] - C0, b[1]), b[2] - b[0], b[3] - b[1], lw=0.8, ec='red', fc='none', ls='--'))
ax.set_title(title + "\n(green = ships, red dashed = rejected: land / too long)", fontsize=10)
plt.tight_layout(); plt.savefig(RESULTS_DIR / 's1_detections_full.png', dpi=150); plt.show()

# three 512x512 crops centred on the densest detection areas
Z = 512
grid = np.zeros((H // Z + 1, W // Z + 1), int)
for x, y in zip(cx, cy): grid[y // Z, x // Z] += 1
cells = np.dstack(np.unravel_index(np.argsort(grid.ravel())[::-1], grid.shape))[0][:3]
fig, axes = plt.subplots(1, 3, figsize=(18, 6.4))
for ax, (gy, gx) in zip(axes, cells):
    y0 = int(np.clip(gy * Z, 0, H - Z)); x0 = int(np.clip(gx * Z, 0, W - Z))
    inside = ships[(cx >= x0) & (cx < x0 + Z) & (cy >= y0) & (cy < y0 + Z)]
    draw(ax, s1_gray[y0:y0 + Z, x0:x0 + Z], inside, x0, y0, lw=1.5)
    lon_c, lat_c = warp_transform(S1_CRS, 'EPSG:4326', *[[v] for v in rasterio.transform.xy(S1_TRANSFORM, y0 + Z // 2, x0 + Z // 2)])
    ax.set_title(f"{len(inside)} ships | centre {lat_c[0]:.3f}°N {lon_c[0]:.3f}°E | 5.12 km wide", fontsize=10)
plt.tight_layout(); plt.savefig(RESULTS_DIR / 's1_detections_zoom.png', dpi=150); plt.show()

# %% [markdown]
# ## 9. Accuracy on Sentinel-1: a hand-labelled crop
# 
# The Sentinel-1 scene has no ground truth, so SSDD test metrics alone cannot show how well the model transfers. This cell exports a 1024×1024 sea crop (`s1_eval_crop.png`).
# 
# 1. Label every ship in it with any YOLO-format tool, such as makesense.ai or CVAT.
# 2. Save the label file as `results/s1_eval_crop.txt`, or as `s1_eval_crop.txt` in your Drive folder.
# 3. Re-run the cell to get precision and recall on real Sentinel-1 data.
# 
# Matching uses IoU ≥ 0.3, because at 10 m a ship covers only a few pixels and a one-pixel box offset already costs a lot of IoU. The IoU ≥ 0.5 figures are reported too.

# %% [cell 20]
# ============================================================
# 9. Export crop for labelling / evaluate if labels exist
# ============================================================
CROP = 1024
best_score, crop_xy = -1, None
for y0 in range(0, H - CROP + 1, 256):
    for x0 in range(0, W - CROP + 1, 256):
        if sea[y0:y0 + CROP, x0:x0 + CROP].mean() < 0.95: continue
        n = int(((cx >= x0) & (cx < x0 + CROP) & (cy >= y0) & (cy < y0 + CROP)).sum())
        if n > best_score: best_score, crop_xy = n, (x0, y0)
if crop_xy is None:
    print("No 1024x1024 crop that is >95% sea; lower the threshold or CROP size.")
else:
    X0, Y0 = crop_xy
    cv2.imwrite(str(RESULTS_DIR / 's1_eval_crop.png'), s1_gray[Y0:Y0 + CROP, X0:X0 + CROP])
    (RESULTS_DIR / 's1_eval_crop.json').write_text(json.dumps({'x0': X0, 'y0': Y0, 'size': CROP}))
    print(f"Crop exported at x={X0}, y={Y0} ({best_score} predicted ships inside)")

    label_file = next((p for p in [RESULTS_DIR / 's1_eval_crop.txt', DRIVE_DIR / 's1_eval_crop.txt'] if p.exists()), None)
    if label_file is None:
        print("No labels yet: label s1_eval_crop.png (YOLO format) and re-run this cell.")
    else:
        gt = []
        for line in label_file.read_text().split('\n'):
            if line.strip():
                _, a, b, c, d = map(float, line.split())
                gt.append([(a - c / 2) * CROP, (b - d / 2) * CROP, (a + c / 2) * CROP, (b + d / 2) * CROP])
        gt = torch.tensor(gt, dtype=torch.float32).reshape(-1, 4)
        inside = (cx >= X0) & (cx < X0 + CROP) & (cy >= Y0) & (cy < Y0 + CROP)
        pr = torch.from_numpy(ships[inside][:, :4] - np.array([X0, Y0, X0, Y0], np.float32))
        crop_metrics = {'gt_ships': len(gt), 'predicted': len(pr)}
        for thr in (0.3, 0.5):
            iou = torchvision.ops.box_iou(pr, gt) if len(pr) and len(gt) else torch.zeros(len(pr), len(gt))
            matched_gt, tp = set(), 0
            for i in torch.argsort(torch.from_numpy(ships[inside][:, 4]), descending=True).tolist():
                if iou.shape[1] == 0: break
                j = int(iou[i].argmax())
                if iou[i, j] >= thr and j not in matched_gt: matched_gt.add(j); tp += 1
            p = tp / max(len(pr), 1); r = tp / max(len(gt), 1)
            crop_metrics[f'iou{thr}'] = {'tp': tp, 'fp': len(pr) - tp, 'fn': len(gt) - tp,
                                         'precision': round(p, 3), 'recall': round(r, 3), 'f1': round(2 * p * r / (p + r + 1e-9), 3)}
        (RESULTS_DIR / 's1_crop_metrics.json').write_text(json.dumps(crop_metrics, indent=2))
        print(json.dumps(crop_metrics, indent=2))

# %% [markdown]
# ## 10. Domain-shift analysis: SSDD vs Sentinel-1
# 
# This section quantifies three gaps between the training data and the real scene:
# - **Intensity:** grey-level histograms after mapping.
# - **Object scale:** ship size in pixels, as the model sees it.
# - **Confidence:** how sure the model is on each domain.
# 
# These are the numbers for the report's discussion section. Further gaps to discuss there, each visible in the figures:
# - sidelobe crosses around large ships;
# - port structures and jetties;
# - VV-only polarisation versus SSDD's mixed polarisations;
# - wind streaks and current fronts;
# - the swath edge.

# %% [cell 22]
# ============================================================
# 10. Domain-shift figure and numbers
# ============================================================
test_imgs = sorted((YOLO_DIR / 'images' / 'test').iterdir())
ssdd_conf = []
for i in range(0, len(test_imgs), 32):
    for r in det_model.predict([str(p) for p in test_imgs[i:i + 32]], imgsz=IMGSZ, conf=CONF_THRESH, device=DEVICE, verbose=False):
        ssdd_conf += r.boxes.conf.cpu().tolist()

upscale = IMGSZ / TILE
s1_long_model_px = np.maximum(ships[:, 2] - ships[:, 0], ships[:, 3] - ships[:, 1]) * upscale
ssdd_long_model_px = []
for p in ssdd_train_imgs:
    Wi, Hi = Image.open(p).size; s = IMGSZ / max(Wi, Hi)
    for line in (YOLO_DIR / 'labels' / 'train' / f"{p.stem}.txt").read_text().splitlines():
        _, _, _, w_, h_ = map(float, line.split()); ssdd_long_model_px.append(max(w_ * Wi, h_ * Hi) * s)

s1_pix = s1_gray[sea][::50]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
axes[0].hist(ssdd_pix, bins=64, range=(0, 255), density=True, alpha=0.6, label='SSDD train')
axes[0].hist(s1_pix, bins=64, range=(0, 255), density=True, alpha=0.6, label='Sentinel-1 sea (mapped)')
axes[0].set_yscale('log'); axes[0].set_xlabel('Grey level'); axes[0].set_title('Intensity'); axes[0].legend()
bins = np.linspace(0, 200, 41)
axes[1].hist(ssdd_long_model_px, bins=bins, density=True, alpha=0.6, label='SSDD train labels')
axes[1].hist(s1_long_model_px, bins=bins, density=True, alpha=0.6, label='Sentinel-1 detections')
axes[1].set_xlabel('Ship long side at model input (px)'); axes[1].set_title('Object scale'); axes[1].legend()
axes[2].hist(ssdd_conf, bins=20, range=(0, 1), density=True, alpha=0.6, label='SSDD test')
axes[2].hist(ships[:, 4], bins=20, range=(0, 1), density=True, alpha=0.6, label='Sentinel-1')
axes[2].set_xlabel('Detection confidence'); axes[2].set_title('Model confidence'); axes[2].legend()
plt.tight_layout(); plt.savefig(RESULTS_DIR / 'domain_shift.png', dpi=120); plt.show()

DOMAIN_SHIFT = {
    'ssdd_median_gray': SSDD_MEDIAN_GRAY,
    's1_sea_median_gray': float(np.median(s1_pix)),
    'ssdd_ship_len_model_px_median': float(np.median(ssdd_long_model_px)),
    's1_ship_len_model_px_median': float(np.median(s1_long_model_px)) if len(ships) else None,
    'ssdd_test_conf_median': float(np.median(ssdd_conf)) if ssdd_conf else None,
    's1_conf_median': float(np.median(ships[:, 4])) if len(ships) else None,
    'detections_rejected_on_land': FILTER_COUNTS['removed_land'],
    'detections_rejected_too_long': FILTER_COUNTS['removed_too_long'],
}
(RESULTS_DIR / 'domain_shift.json').write_text(json.dumps(DOMAIN_SHIFT, indent=2))
print(json.dumps(DOMAIN_SHIFT, indent=2))

# %% [cell 23]
# ============================================================
# 11. Summary + package deliverables
# ============================================================
summary = {
    'dataset': {'name': 'SSDD (official release)', 'split_rule': 'file number ending 1 or 9 -> test',
                **{k: stats[k] for k in ('train', 'val', 'test')}},
    'model': {'architecture': 'YOLOv8n', 'init': PRETRAINED, 'params_M': round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2),
              'epochs_run': int(model.trainer.epoch + 1), 'imgsz': IMGSZ, 'ultralytics': ultralytics.__version__},
    'ssdd_test_metrics': TEST_METRICS,
    'sentinel1_scene': meta,
    'sentinel1_inference': {'tile': TILE, 'overlap': TILE_OVERLAP, 'conf': CONF_THRESH, 'nms_iou': NMS_IOU,
                            'land_threshold_db': LAND_THRESH_DB, **FILTER_COUNTS},
    'domain_shift': DOMAIN_SHIFT,
}
(RESULTS_DIR / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))

# deliverables only: results, metrics, best weights, training curves (no raw data, no caches)
pkg = BASE_DIR / 'deliverables'
if pkg.exists(): shutil.rmtree(pkg)
shutil.copytree(RESULTS_DIR, pkg / 'results')
shutil.copy(META_PATH, pkg / 'results' / 'scene_meta.json')
(pkg / 'weights').mkdir(parents=True); shutil.copy(BEST_PT, pkg / 'weights' / 'best.pt')
for name in ['results.csv', 'results.png', 'args.yaml', 'BoxPR_curve.png', 'BoxF1_curve.png', 'confusion_matrix.png']:
    if (RUN_DIR / name).exists(): shutil.copy(RUN_DIR / name, pkg / 'results' / f"train_{name}")
for split in ('val', 'test'):
    for name in ['BoxPR_curve.png', 'confusion_matrix.png']:
        p = RUNS_DIR / f'eval_{split}' / name
        if p.exists(): shutil.copy(p, pkg / 'results' / f"{split}_{name}")
zip_path = shutil.make_archive(str(BASE_DIR / 'sar_ship_detection_deliverables'), 'zip', pkg)
print("Deliverables:", zip_path)
if IN_COLAB:
    shutil.copy(zip_path, DRIVE_DIR / Path(zip_path).name)
    print("Copied to Drive:", DRIVE_DIR / Path(zip_path).name)
