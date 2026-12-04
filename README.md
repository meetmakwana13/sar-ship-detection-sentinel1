# Ship Detection in Sentinel-1 SAR Imagery with YOLOv8

**Self-project** · Python · PyTorch · Ultralytics YOLOv8 · Google Earth Engine · Rasterio · OpenCV

A YOLOv8n ship detector trained on the public **SSDD** SAR dataset, tested on SSDD's official test split, and then run on a **real Sentinel-1 scene** of the Singapore Strait. The pipeline goes all the way from the dataset to georeferenced ship points you can open in QGIS.

The hard part was not training. A model that scores 0.99 on a benchmark can fail on a new satellite scene. Most of this project is about closing that gap: matching the intensity of the new scene to the training data, getting the ship size right, masking land and checking the result.

![Ship detections on a Sentinel-1 scene, zoomed crops](results/s1_detections_zoom.png)
*Three 5 km crops of the Singapore Strait anchorage (Sentinel-1A, 6 Oct 2023, VV). Green boxes are ship detections.*

---

## Results at a glance

| Evaluation | Precision | Recall | F1 | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| SSDD validation (93 images, 178 ships) | 0.972 | 0.978 | 0.975 | 0.990 | 0.729 |
| **SSDD official test split (232 images, 546 ships)** | **0.969** | **0.957** | **0.963** | **0.988** | **0.696** |

**On the real Sentinel-1 scene** (`S1A_IW_GRDH_1SDV_20231006T112546_…_E442`, 6 Oct 2023, ascending pass):

| Step | Count |
|---|---|
| Raw detections from all tiles | 125 |
| After merging overlapping tiles (global NMS) | 87 |
| Removed: centre on land | 2 |
| Removed: longer than 450 m (jetties, breakwaters) | 2 |
| **Final ship detections, each with latitude and longitude** | **83** |

Outputs: [`results/s1_detections.geojson`](results/s1_detections.geojson) and [`results/s1_detections.csv`](results/s1_detections.csv). The full write-up is in [`report/Technical_Report.pdf`](report/Technical_Report.pdf).

---

## Pipeline

```mermaid
flowchart LR
    A[SSDD dataset<br/>1,160 SAR chips] --> B[VOC XML to YOLO labels<br/>official train/test split]
    B --> C[Fine-tune YOLOv8n<br/>COCO weights, 100 epochs]
    C --> D[Evaluate on<br/>SSDD test split]
    E[Google Earth Engine<br/>Sentinel-1 IW GRD, VV] --> F[Mask no-data and land<br/>map dB to SSDD grey levels]
    F --> G[Tile 320 px, 64 px overlap<br/>upsample 2x]
    C --> G
    G --> H[Global NMS<br/>land and length filters]
    H --> I[Georeference<br/>CSV + GeoJSON]
    H --> J[Domain-shift analysis]
```

### 1. Dataset: SSDD

[SSDD](https://github.com/TianwenZhang0825/Official-SSDD) (Zhang et al., 2021) is the standard public benchmark for SAR ship detection: 1,160 image chips from RadarSat-2, TerraSAR-X and Sentinel-1, at 1–15 m resolution, with 2,587 annotated ship boxes.

- **Official split.** Images whose file number ends in 1 or 9 are the test set (232 images). This keeps the results comparable with published papers.
- **Validation set.** 10% of the training images (seed 0) are held out to pick the best epoch. The test set is used once, at the end.
- **Label conversion.** VOC XML boxes are converted to YOLO format. Image sizes are read from the image files, not trusted from the XML.
- **Label check.** Labels are drawn on random images before training. This is the cheapest way to catch a conversion bug.

| Split | Images | Ships | Used for |
|---|---|---|---|
| train | 835 | 1,863 | Weight updates |
| val | 93 | 178 | Choosing the best epoch |
| test | 232 | 546 | Final numbers only |

![Label check](results/ssdd_label_check.png)

Half of all training ships are shorter than 36 px (10th percentile 16 px), so this is a **small-object** problem:

<img src="results/ssdd_box_sizes.png" width="480">

### 2. Model: YOLOv8n

| Part | What it is | Why it matters here |
|---|---|---|
| Backbone | CSP-Darknet with C2f blocks and SPPF | Light (3.0 M parameters), trains in about 30 min on a free T4 GPU |
| Neck | PAN-FPN, fusing features top-down and bottom-up | Combines fine detail with context |
| Head | Decoupled, anchor-free, strides 8 / 16 / 32 | No anchor tuning for long, thin ships; the stride-8 level catches small ships |

**SAR-specific training choices**

| Setting | Value | Reason |
|---|---|---|
| Start weights | COCO-pretrained `yolov8n.pt` | Only 835 training images, so pretrained low-level filters help |
| Image size | 640 | Keeps small ships above the stride-8 grid |
| Flips | horizontal 0.5, vertical 0.5 | Seen from above, a ship has no "up" |
| Colour jitter | hue 0, saturation 0, brightness 0.4 | SAR is single-channel: only brightness jitter makes sense |
| Mosaic / mixup | 1.0 / 0.1, mosaic off for the last 10 epochs | More scale and context variety |
| Scale jitter | 0.5 | Covers SSDD's 1–15 m resolution range |
| Seed | 0, deterministic | Reproducible results |

![Training curves](results/train_results.png)

### 3. Evaluation on SSDD

Metrics are computed at confidence 0.001 so the whole precision–recall curve is used (a higher threshold cuts the curve and understates mAP). Precision and recall are reported at the F1-optimal threshold.

<p float="left">
  <img src="results/test_BoxPR_curve.png" width="48%">
  <img src="results/test_confusion_matrix.png" width="48%">
</p>

### 4. Getting a real Sentinel-1 scene

The scene comes from Google Earth Engine (`COPERNICUS/S1_GRD`): IW mode, VV polarisation, 10 m pixels, already calibrated to σ⁰ in dB and terrain-corrected.

- The script only accepts an image whose footprint **contains the whole area of interest**. An earlier export was 78% empty because the swath edge cut through it.
- The product ID, time, orbit and pass are saved to [`results/scene_meta.json`](results/scene_meta.json), so the result can be traced back to its source.
- Area: eastern Singapore Strait (104.05–104.20° E, 1.15–1.35° N), one of the busiest anchorages in the world, with port structures close by.

### 5. Preprocessing: making Sentinel-1 look like the training data

![Preprocessing](results/s1_preprocessing.png)
*Left: σ⁰ VV in dB. Middle: mapped to SSDD grey levels (what the model sees). Right: automatic land mask in red.*

1. **No-data.** Pixels outside the swath are excluded from every statistic.
2. **Land mask.** Backscatter is averaged to 40 m, median-filtered over 600 m and split with an Otsu threshold (−15.8 dB here). Land and ports are bright and textured; a ship is too small to move a 600 m median. The mask is then grown by 80 m to cover quays.
3. **Intensity matching.** SSDD images are 8-bit. The scene's sea median (in dB) is mapped to SSDD's median grey level (29), and its 99.95th sea percentile to 255. This one documented linear rule replaced an earlier log + CLAHE stretch that the model had never seen during training.
4. **Tiling.** 320 px tiles (3.2 km) with 64 px overlap. The model upsamples each tile 2×, which puts a 50–300 m ship at 10–60 px, the same size range as SSDD ships.

### 6. Tiled inference and filtering

- Boxes touching an **inner** tile edge are dropped. The overlap (64 px) is longer than the longest ship (45 px), so every ship is still seen whole in a neighbouring tile, and half-ships never compete in NMS.
- **Global NMS** (IoU 0.3) merges duplicates across tiles.
- Detections are removed if their centre is on land or outside the swath, or if they are longer than 450 m (jetties and breakwaters).
- Every detection is converted from pixel to map coordinates with the raster's affine transform, then to WGS84 latitude and longitude.

![Full scene](results/s1_detections_full.png)
*Green: ships. Red dashed: rejected (land or too long).*

### 7. Domain-shift analysis

A benchmark score says little about a new sensor. Section 10 of the notebook measures three gaps between SSDD and the real scene:

![Domain shift](results/domain_shift.png)

| Gap | SSDD | Sentinel-1 scene | What it means |
|---|---|---|---|
| Sea grey level | 29 | 28 | Intensity matching worked |
| Median ship length at model input | 48 px | 38 px | Sentinel-1 ships are smaller to the model: small-ship recall is the weak point |
| Median confidence | 0.80 | 0.75 | Slightly less certain on the new sensor; 13 of 83 detections are below 0.5 |

### What I found by looking at the detections

- The dense anchorage in the north is detected well, and boxes follow the hull for both horizontal and vertical headings.
- Bright sidelobe crosses around large ships are not reported as extra ships, but on the strongest targets the box sometimes grows to include part of the cross.
- Ships moored at jetty heads merge with the pier. Two such detections were over 450 m and were removed, so some real moored ships are lost.
- No false alarms on open-sea wind and current streaks.
- Several faint point targets in the south were not detected at confidence 0.25. Without AIS data I can't tell whether they are small boats or clutter.

### Limitations and next steps

- **No ground truth on the Sentinel-1 scene.** Section 9 of the notebook exports a 1024×1024 sea crop for hand-labelling and then computes precision and recall on it. Matching against **AIS** ship positions would be the proper check.
- **Small vessels** are the main weakness. Fine-tuning on a Sentinel-1-only dataset such as **LS-SSDD-v1.0** would help most.
- VV only. Adding VH would help separate ships from sea clutter.

---

## Repository layout

```
sar-ship-detection-sentinel1/
├── notebooks/SAR_ship_detection_colab.ipynb   # full pipeline, run top to bottom in Colab
├── src/sar_ship_detection.py                  # same pipeline as a plain script, easier to read
├── src/make_report.py                         # rebuilds report/Technical_Report.pdf from results/
├── src/report_observations.json               # notes from visual inspection, used in the report
├── report/Technical_Report.pdf                # 7-page technical report
├── results/                                   # metrics, figures, detections (CSV + GeoJSON), run summary
├── weights/best.pt                            # trained YOLOv8n weights (6 MB)
└── requirements.txt
```

## How to run it

1. Open `notebooks/SAR_ship_detection_colab.ipynb` in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. In the configuration cell, set `GEE_PROJECT` to your own Google Earth Engine project ID.
3. **Runtime → Run all.** Training takes about 30 minutes.

If Google Drive's download quota blocks the automatic SSDD download, get SSDD from the [official repository](https://github.com/TianwenZhang0825/Official-SSDD) and put the archive at `MyDrive/SAR_Ship_Data/SSDD.zip`.

**Only want to run the trained model?**

```python
from ultralytics import YOLO
model = YOLO("weights/best.pt")
results = model.predict("your_sar_chip.png", imgsz=640, conf=0.25)
```

## References

- T. Zhang et al., "SAR Ship Detection Dataset (SSDD): Official Release and Comprehensive Data Analysis," *Remote Sensing* 13(18):3690, 2021.
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- Sentinel-1 GRD on Google Earth Engine: `COPERNICUS/S1_GRD`

---
**Author:** Meetkumar Makwana · M.Tech Remote Sensing, IIT Bombay · [GitHub](https://github.com/meetmakwana13) · [LinkedIn](https://linkedin.com/in/meetkumar-makwana)
