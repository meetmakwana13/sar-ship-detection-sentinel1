"""Build the technical report PDF from the outputs of SAR_ship_detection_colab.ipynb.

Every number in the report is read from files written by the pipeline run:
results/summary.json, results/metrics.csv, results/dataset_stats.json, results/domain_shift.json,
results/s1_crop_metrics.json (optional) and the figures in results/ and the training run directory.

Usage (outside the notebook):
    python make_report.py --results sar_detection/results --run sar_detection/runs/yolov8n_ssdd \
                          --runs sar_detection/runs --out Technical_Report.pdf
"""
import csv, json, argparse
from pathlib import Path


def build_report(results_dir, run_dir, runs_dir, out_pdf, author='Candidate', observations=None):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    Image as RLImage, PageBreak, KeepTogether)
    from PIL import Image as PILImage

    results_dir, run_dir, runs_dir = Path(results_dir), Path(run_dir), Path(runs_dir)
    S = json.loads((results_dir / 'summary.json').read_text())
    DS = json.loads((results_dir / 'domain_shift.json').read_text())
    metrics = list(csv.DictReader(open(results_dir / 'metrics.csv')))
    crop_path = results_dir / 's1_crop_metrics.json'
    crop = json.loads(crop_path.read_text()) if crop_path.exists() else None
    meta, inf, ds, mdl = S['sentinel1_scene'], S['sentinel1_inference'], S['dataset'], S['model']
    test = S['ssdd_test_metrics']

    ss = getSampleStyleSheet()
    H1 = ParagraphStyle('H1', parent=ss['Heading1'], fontSize=14, spaceBefore=10, spaceAfter=6)
    H2 = ParagraphStyle('H2', parent=ss['Heading2'], fontSize=11.5, spaceBefore=8, spaceAfter=4)
    B = ParagraphStyle('B', parent=ss['BodyText'], fontSize=9.5, leading=13)
    CAP = ParagraphStyle('CAP', parent=B, fontSize=8, textColor=colors.HexColor('#555555'), spaceAfter=8)
    BUL = ParagraphStyle('BUL', parent=B, leftIndent=12, bulletIndent=2)
    W = A4[0] - 4 * cm

    def table(rows, widths=None, header=True):
        t = Table(rows, colWidths=widths, hAlign='LEFT')
        st = [('FONT', (0, 0), (-1, -1), 'Helvetica', 8.5), ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')),
              ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3)]
        if header:
            st += [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8eef7')), ('FONT', (0, 0), (-1, 0), 'Helvetica-Bold', 8.5)]
        t.setStyle(TableStyle(st))
        return KeepTogether([t])

    def P(x, style=B):
        return Paragraph(str(x), style)

    def fig(path, caption, max_h=11 * cm):
        path = Path(path)
        if not path.exists():
            return [P(f"<i>[figure not found: {path.name}]</i>", CAP)]
        w, h = PILImage.open(path).size
        scale = min(W / w, max_h / h)
        return [KeepTogether([RLImage(str(path), w * scale, h * scale), P(caption, CAP)])]

    def bullets(items):
        return [Paragraph(i, BUL, bulletText='•') for i in items]

    f3 = lambda v: f"{float(v):.3f}" if v not in (None, '') else 'n/a'
    story = []

    # ---------------- title
    story += [P("Ship Detection in Sentinel-1 SAR Imagery using YOLOv8n", ss['Title']),
              P(f"Technical report &nbsp;|&nbsp; {author}", ParagraphStyle('sub', parent=B, alignment=1)), Spacer(1, 8)]
    story += [P("<b>Summary.</b> A COCO-pretrained YOLOv8n detector was fine-tuned on the SSDD SAR ship dataset "
                f"({ds['train']['images']} train / {ds['val']['images']} val / {ds['test']['images']} test images). "
                f"On the official SSDD test split it reaches precision {f3(test['precision'])}, recall {f3(test['recall'])}, "
                f"mAP50 {f3(test['mAP50'])} and mAP50-95 {f3(test['mAP50_95'])}. The model was applied to the Sentinel-1 "
                f"IW GRD scene {meta['product_id']} ({meta['start_utc'][:10]}, Singapore Strait) with tiled inference, "
                f"land masking and global NMS, producing {inf['final_ships']} ship detections with geographic coordinates.")]

    # ---------------- 1 dataset
    story += [P("1. Dataset", H1)]
    story += [P("<b>SSDD</b> (SAR Ship Detection Dataset, official release, Zhang et al., <i>Remote Sensing</i> 13(18):3690, 2021) "
                f"contains {sum(ds[k]['images'] for k in ('train','val','test')):,} SAR images ({sum(ds[k]['ships'] for k in ('train','val','test')):,} annotated ship boxes in the release used here) from RadarSat-2, TerraSAR-X and Sentinel-1, at 1-15 m resolution "
                "and HH/VV/VH/HV polarisations. It was chosen because (i) it is the standard public benchmark for SAR ship detection, "
                "(ii) its official split (image numbers ending in 1 or 9 form the test set) allows comparison with published "
                "results, and (iii) it includes Sentinel-1 imagery, narrowing the gap to the inference scene. The same dataset "
                "is used for training, model selection and reported metrics.")]
    rows = [['Split', 'Images', 'Ships', 'Role']]
    for k, role in [('train', 'Weight updates'), ('val', 'Best-epoch selection (10% of official train, seed 0)'), ('test', 'Final metrics only (official test split)')]:
        rows.append([k, ds[k]['images'], ds[k]['ships'], role])
    story += [table(rows, [2.2 * cm, 2 * cm, 2 * cm, W - 6.2 * cm]), Spacer(1, 6)]
    story += [P("<b>Preprocessing.</b> VOC XML horizontal boxes (<i>bndbox</i>) were parsed into YOLO format, using image "
                "dimensions read from the image files. Rotated-box annotations were ignored. Images were copied without "
                "re-encoding; scaling to [0, 1] and letterboxing to 640 px are done by the data loader. The converted labels "
                "were checked visually before training (figure 1).")]
    story += fig(results_dir / 'ssdd_label_check.png', "Figure 1 - Random SSDD training images with converted labels.", 7 * cm)

    # ---------------- 2 model
    story += [P("2. Model architecture and training", H1)]
    story += [P(f"<b>YOLOv8n</b> (Ultralytics {mdl['ultralytics']}, {mdl['params_M']} M parameters) has three parts: "
                "a CSP-Darknet backbone with C2f blocks and an SPPF layer; a PAN-FPN neck; and a decoupled, anchor-free head "
                "predicting at strides 8, 16 and 32. The loss is CIoU + DFL for boxes and BCE for class. "
                "The stride-8 level matters for the small ships typical of SAR. Training starts from COCO-pretrained weights "
                f"and runs on a single class ('ship'). {mdl['epochs_run']} epochs were run; the checkpoint with the best "
                "validation mAP50-95 is used everywhere below.")]
    # hyperparameters are read from the run's own args.yaml, so the table always matches what was trained
    import yaml
    A = yaml.safe_load(open(run_dir / 'args.yaml')) if (run_dir / 'args.yaml').exists() else {}
    g = lambda k: A.get(k, 'n/a')
    sched = 'Cosine' if g('cos_lr') is True else 'Linear'
    hp = [['Hyperparameter', 'Value (from args.yaml)', 'Reason'],
          ['Initial weights', str(g('model')), 'COCO-pretrained: faster convergence on a small dataset'],
          ['Image size', str(g('imgsz')), 'SSDD images are about 500 px; keeps small ships above the stride-8 grid'],
          ['Optimiser', f"{g('optimizer')}, lr0 {g('lr0')}, momentum {g('momentum')}, wd {g('weight_decay')}", 'Standard fine-tuning setting'],
          ['LR schedule', f"{sched} decay to lr0 x {g('lrf')}, {g('warmup_epochs')} warm-up epochs", 'Stable for small datasets'],
          ['Batch / epochs / patience', f"{g('batch')} / {g('epochs')} / {g('patience')}", 'Fits T4 GPU memory; early stopping'],
          ['Flips (lr / ud)', f"{g('fliplr')} / {g('flipud')}", 'Overhead SAR has no preferred orientation'],
          ['HSV jitter (h / s / v)', f"{g('hsv_h')} / {g('hsv_s')} / {g('hsv_v')}", 'Grayscale data: only brightness jitter is meaningful'],
          ['Mosaic / mixup / close_mosaic', f"{g('mosaic')} / {g('mixup')} / {g('close_mosaic')}", 'Scale and context diversity'],
          ['Translate / scale', f"{g('translate')} / {g('scale')}", 'Covers the 1-15 m resolution range'],
          ['Seed / deterministic', f"{g('seed')} / {g('deterministic')}", 'Reproducibility']]
    story += [table([[P(c) for c in r] for r in hp], [3.6 * cm, 5.4 * cm, W - 9 * cm])]
    story += fig(run_dir / 'results.png', "Figure 2 - Training and validation losses and metrics per epoch.", 8 * cm)

    # ---------------- 3 evaluation
    story += [P("3. Evaluation on SSDD", H1)]
    story += [P("Metrics were computed at <i>conf</i> = 0.001 (full precision-recall curve) and NMS IoU 0.7. "
                "Precision and recall are reported at the F1-optimal confidence threshold.")]
    rows = [['Split', 'Images', 'Ships', 'Precision', 'Recall', 'F1', 'mAP50', 'mAP50-95']]
    for m in metrics:
        rows.append([m['split'], m['images'], m['ships'], f3(m['precision']), f3(m['recall']), f3(m['f1']), f3(m['mAP50']), f3(m['mAP50_95'])])
    story += [table(rows), Spacer(1, 6)]
    story += fig(runs_dir / 'eval_test' / 'BoxPR_curve.png', "Figure 3 - Precision-recall curve on the SSDD test split.", 7 * cm)

    # ---------------- 4 sentinel-1
    story += [P("4. Sentinel-1 data source and preprocessing", H1)]
    mrows = [['Field', 'Value'], ['Product', meta['product_id']], ['Platform / mode / product', f"{meta['platform']} / {meta['mode']} / {meta['product_type']}-{meta['resolution_class']}"],
             ['Acquisition start (UTC)', meta['start_utc']], ['Absolute orbit', meta.get('absolute_orbit', '')]]
    if 'pass' in meta: mrows.append(['Pass / relative orbit', f"{meta['pass']} / {meta.get('relative_orbit', '')}"])
    if 'coverage_of_roi' in meta: mrows.append(['ROI coverage', f"{100 * float(meta['coverage_of_roi']):.0f}%"])
    mrows += [['Source', meta['source']], ['Band used', meta['band'] + ', 10 m pixel spacing']]
    story += [table([[P(a), P(b)] for a, b in mrows], [4.5 * cm, W - 4.5 * cm])]
    story += [Spacer(1, 6), P("<b>Already applied by Google Earth Engine:</b> orbit correction, GRD border-noise and thermal-noise "
                              "removal, radiometric calibration to sigma-0 and Range-Doppler terrain correction, output in dB. "
                              "These were not re-applied.")]
    story += [P("<b>Our preprocessing steps:</b>")]
    story += bullets([
        "No-data pixels outside the swath (NaN) are masked out of all statistics and filled with neutral grey.",
        f"Land mask: power is block-averaged to 40 m, median-filtered over 600 m and thresholded with Otsu (threshold {inf['land_threshold_db']:.1f} dB). "
        "The mask is then dilated by 80 m.",
        f"Intensity mapping to the training domain: dB values are mapped linearly so that the sea median equals SSDD's median grey "
        f"level ({DS['ssdd_median_gray']:.0f}) and the 99.95th sea percentile maps to 255.",
        f"Tiling: {inf['tile']} px tiles (3.2 km) with {inf['overlap']} px overlap. The model upsamples each tile 2x, so 50-300 m ships "
        "(5-30 px at 10 m) appear at SSDD-like pixel sizes."])
    story += fig(results_dir / 's1_preprocessing.png', "Figure 4 - sigma-0 VV in dB, the mapped model input, and the land mask.", 9 * cm)

    # ---------------- 5 inference
    story += [P("5. Inference results and observations", H1)]
    story += [P(f"Detections touching an interior tile edge are discarded: the overlap is larger than the longest ship, so each ship "
                f"is seen whole in a neighbouring tile. Global NMS (IoU {inf['nms_iou']}) merges the tiles. Detections are then dropped "
                f"if their centre is on land or outside the swath, or if they are longer than 450 m (jetties, breakwaters). "
                f"Confidence threshold: {inf['conf']}.")]
    rows = [['Stage', 'Count'], ['Raw tile detections', inf['raw_tile_detections']], ['After global NMS', inf['after_nms']],
            ['Removed: centre on land', inf['removed_land']], ['Removed: outside swath', inf['removed_nodata']],
            ['Removed: longer than 450 m', inf['removed_too_long']], ['Final ship detections', inf['final_ships']]]
    story += [table(rows, [6 * cm, 3 * cm])]
    story += fig(results_dir / 's1_detections_full.png', "Figure 5 - Ship detections on the Sentinel-1 scene. Green: accepted. "
                 "Red dashed: rejected by the land or length filter. Georeferenced list: s1_detections.csv / .geojson.", 15 * cm)
    story += fig(results_dir / 's1_detections_zoom.png', "Figure 6 - Zoomed 5.12 km crops of the densest detection areas.", 7 * cm)
    if observations:
        story += [P("<b>Observations from visual inspection of figures 5-6:</b>")]
        story += bullets(observations)
    if crop:
        r3, r5 = crop['iou0.3'], crop['iou0.5']
        story += [P(f"<b>Accuracy on a hand-labelled Sentinel-1 crop</b> (1024 x 1024 px, {crop['gt_ships']} labelled ships):")]
        story += [table([['IoU match', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'],
                         ['0.3', r3['tp'], r3['fp'], r3['fn'], r3['precision'], r3['recall'], r3['f1']],
                         ['0.5', r5['tp'], r5['fp'], r5['fn'], r5['precision'], r5['recall'], r5['f1']]])]
    else:
        story += [P("<i>No hand-labelled ground truth was provided for the Sentinel-1 scene. Accuracy on real Sentinel-1 data is "
                    "therefore assessed qualitatively (figures 5-6) and through the domain-shift indicators in section 6.</i>")]

    # ---------------- 6 domain shift
    story += [P("6. Domain shift: from SSDD to Sentinel-1", H1)]
    story += fig(results_dir / 'domain_shift.png', "Figure 7 - Grey-level distribution, ship size at model input, and detection confidence: SSDD vs Sentinel-1.", 5.5 * cm)
    rows = [['Indicator', 'SSDD', 'Sentinel-1'],
            ['Median grey level (sea)', f"{DS['ssdd_median_gray']:.0f}", f"{DS['s1_sea_median_gray']:.0f}"],
            ['Median ship length at model input (px)', f"{DS['ssdd_ship_len_model_px_median']:.1f}", f3(DS['s1_ship_len_model_px_median'])],
            ['Median detection confidence', f3(DS['ssdd_test_conf_median']), f3(DS['s1_conf_median'])]]
    story += [table(rows, [7 * cm, 3 * cm, 3 * cm])]
    story += [Spacer(1, 4), P("<b>Challenges observed when transferring the model:</b>")]
    story += bullets([
        "<b>Resolution:</b> SSDD mixes 1-15 m imagery, while Sentinel-1 GRD has 10 m pixels and about 20 x 22 m resolution. "
        "Ships occupy only a few pixels, so the tiles were upsampled 2x to match the training scale.",
        "<b>Radiometry:</b> SSDD chips are 8-bit display images of unknown scaling; Sentinel-1 is calibrated sigma-0 in dB. "
        "The intensity mapping aligns the sea level, but ship-to-sea contrast still differs.",
        f"<b>Land and port structures:</b> coastlines, quays and jetties are strong scatterers. {inf['removed_land']} detections fell on "
        f"land and {inf['removed_too_long']} were longer than any ship. Harbour scenes are only a minority of SSDD's training images.",
        "<b>SAR artefacts:</b> sidelobe crosses around large ships stretch or split boxes; wakes and azimuth ambiguities can cause false alarms.",
        "<b>Sea state and polarisation:</b> wind streaks and current fronts change the clutter. The scene is VV only, while SSDD mixes polarisations.",
        "<b>Swath edge:</b> no-data borders never occur in curated chips; they are masked, and tiles that are mostly empty are skipped."])

    # ---------------- 7 limitations
    story += [P("7. Limitations and next steps", H1)]
    story += bullets([
        "Hand-label more Sentinel-1 ships (or match AIS records) to measure precision and recall on the target domain.",
        "Fine-tune on LS-SSDD-v1.0 (Sentinel-1 only, 15 large scenes) to close the resolution and radiometry gap.",
        "Use oriented boxes (YOLOv8-OBB) for elongated ships, and a CFAR pre-screen or sea-land prior (e.g. SL-SSDD) for near-shore scenes.",
        "Add VH polarisation as a second input channel (better ship-sea contrast)."])
    story += [P("8. Reproducibility", H1)]
    story += [P("All results come from one top-to-bottom run of <i>SAR_ship_detection_colab.ipynb</i> on Google Colab (T4 GPU), "
                "with fixed seeds. Outputs: results/ (figures, metrics.csv, s1_detections.csv/.geojson, summary.json) and "
                "weights/best.pt.")]

    SimpleDocTemplate(str(out_pdf), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                      title='Ship Detection in Sentinel-1 SAR Imagery', author=author).build(story)
    return out_pdf


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True); ap.add_argument('--run', required=True)
    ap.add_argument('--runs', required=True); ap.add_argument('--out', default='Technical_Report.pdf')
    ap.add_argument('--author', default='Candidate')
    ap.add_argument('--observations', default=None, help='JSON file with a list of observation strings')
    a = ap.parse_args()
    obs = json.loads(Path(a.observations).read_text()) if a.observations else None
    print(build_report(a.results, a.run, a.runs, a.out, a.author, obs))
