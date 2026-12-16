# Multi-Object Tracking with YOLO26 + Deep OC-SORT

> Video Analysis Project · RT5 · 2026/2027

![Multi-object tracking: YOLO26 + Deep OC-SORT](assets/slides/01_title.jpg)

A complete **tracking-by-detection** pipeline that follows people in video and gives each one a stable identity over time. We pair the **YOLO26** detector with the **Deep OC-SORT** tracker, then evaluate it against **OC-SORT** and **ByteTrack** on the MOT17 benchmark, under controlled stress tests, and on our own real-world video (a 15-second flashmob).

```
video ──► YOLO26 (detector) ──► boxes + scores ──► Deep OC-SORT (tracker) ──► trajectories with identities
```

## Table of contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Limitations](#limitations)
- [Going further](#going-further)
- [References](#references)

---

## Highlights

- **End-to-end pipeline** in a single notebook that runs on Kaggle (T4 GPU) or locally.
- **Fair comparison** of 3 trackers (Deep OC-SORT, OC-SORT, ByteTrack) and 2 ablations (Deep OC-SORT without ReID, without CMC), all using the same detections and the same common hyperparameters.
- **Quantitative evaluation** on MOT17-09 with ground truth: MOTA, MOTP, IDF1, ID switches.
- **Stress tests**: synthetic occlusion, fast motion and scale change, plus progressive severity sweeps.
- **Qualitative study** on our own flashmob video, with ID-birth analysis, track timelines and annotated videos.
- **Bonus extensions**: accuracy/speed Pareto front, ID-switch anatomy, hyperparameter sensitivity, offline tracklet stitching, trajectory maps and appearance-ambiguity analysis.

## How it works

![Two-stage tracking-by-detection pipeline](assets/slides/03_pipeline.jpg)

### 1. Detector: YOLO26

YOLO26 (Ultralytics, late 2025) is **NMS-free**: its head predicts one box per object directly. Here it acts purely as a box provider for the tracker.

| Parameter | Value | Why |
|---|---|---|
| model | `yolo26s.pt` | accuracy / speed trade-off |
| `imgsz` | 1280 | background people are small, so a larger input keeps them detectable |
| `conf` | 0.10 | keep low-confidence boxes (partially hidden people); the tracker filters later |
| `classes` | `[0]` | people only |

<p align="center"><img src="assets/figures/yolo26_detections.png" width="720" alt="YOLO26 detections on one frame"><br><em>YOLO26 on one frame. Dark boxes: score ≥ 0.4 (used by OC-SORT / Deep OC-SORT). Light boxes: low-confidence detections, only used by ByteTrack.</em></p>

### 2. Tracker: Deep OC-SORT

Each track holds a constant-velocity **Kalman filter** with state `[u, v, s, r, u̇, v̇, ṡ]`. At every frame: predict → build a track/detection cost matrix → **Hungarian matching** → Kalman update.

**OC-SORT** (Cao et al., CVPR 2023) makes the filter observation-centric:

| Module | Role |
|---|---|
| **ORU** (Observation-centric Re-Update) | after an occlusion, rebuilds a virtual trajectory and re-runs the Kalman updates to fix the drifted velocity |
| **OCM** (Observation-Centric Momentum) | adds a direction-consistency term to the matching cost |
| **OCR** (Observation-Centric Recovery) | second pass matching lost tracks to leftover detections using their last observation |

![ORU: correcting the Kalman filter when the person reappears](assets/slides/10_oru.jpg)

**Deep OC-SORT** (Maggiolino et al., ICIP 2023) adds:

- **ReID appearance embeddings** (OSNet `osnet_x0_25_msmt17`) with dynamic appearance updates and adaptive weighting;
- **CMC** (Camera Motion Compensation, sparse optical flow + RANSAC) to remove global image motion before matching.

Common hyperparameters for all trackers: `max_age = 60`, `min_hits = 3`, `iou_threshold = 0.3`, `det_thresh = 0.4`.

<details>
<summary><b>More slides: OC-SORT step by step, and what Deep OC-SORT adds</b></summary>

![OC-SORT step by step over three frames](assets/slides/15_ocsort_steps.jpg)

![Deep OC-SORT: appearance and camera compensation](assets/slides/18_deepocsort_appearance_cmc.jpg)

</details>

## Repository structure

```
.
├── notebook/
│   └── Y_EN.ipynb          # full pipeline: install → detection → tracking → evaluation → export
├── presentation/           # slide decks (EN / FR)
├── guides/                 # study guides for each team member (EN / FR, LaTeX + PDF)
├── scripts/                # oral presentation scripts
├── assets/                 # README images: demo GIF, slides, notebook figures
├── requirements.txt
└── README.md
```

Running the notebook produces `results/` with `figures/`, `csv/` and annotated `videos/`, all bundled in `results.zip`.

## Getting started

### Option A: Kaggle (recommended)

1. Create a new Kaggle notebook and import `notebook/Y_EN.ipynb`.
2. **Accelerator**: *Session options → GPU T4 ×2* (only one GPU is used; prefer the T4 over the P100).
3. **Internet: On** (needed for the YOLO26 weights, the OSNet ReID model and the MOT17-09 sequence).
4. **Video**: *Add Input → Upload* a dataset containing `15sec.mp4`. The notebook finds it automatically under `/kaggle/input/`.
5. *(Optional, offline)* attach a dataset holding the `MOT17-09-FRCNN` folder (`img1/`, `gt/gt.txt`, `seqinfo.ini`).
6. *Save Version → Save & Run All*. Outputs land in `/kaggle/working/` (Output tab), including `results.zip`.

Runtime is about 20–30 min for parts 0–6, plus about 15 min for the bonus extensions.

### Option B: Local

```bash
git clone <this-repo-url>
cd <this-repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook/Y_EN.ipynb
```

Place your video in `working/Projet_Tracking/data/` (or anywhere the notebook can find it). Outputs are written to `./working/`. A CUDA GPU is strongly recommended; on CPU the pipeline is very slow.

### Configuration flags

| Flag | Default | Effect |
|---|---|---|
| `RUN_BONUS` | `True` | set to `False` to skip the bonus extensions (part 7) |
| `BONUS_FAST` | `False` | set to `True` for lighter sweeps (about 3× faster) |

> If an import fails after installation (NumPy / OpenCV conflict), restart the kernel and run again from the imports cell without re-running `pip install`.

## Evaluation protocol

**Dataset**: MOT17-09 (MOTChallenge train split): static camera, 1920×1080, 30 fps, 525 frames, 26 annotated pedestrians. We use **our own YOLO26 detections**, so this evaluates the whole detector + tracker pipeline.

| Metric | What it measures |
|---|---|
| **MOTA** | overall quality, dominated by detection errors (FN, FP) |
| **MOTP** | box localisation precision (IoU) |
| **IDF1** | identity fidelity across the whole sequence, the key metric for comparing trackers |
| **ID switches** | how often a ground-truth person changes predicted identity |

**Stress tests** (applied to MOT17-09 so the same metrics still apply):

| Condition | Perturbation | Tests |
|---|---|---|
| ideal | original sequence | reference |
| occlusion | grey vertical band (12 % of width) at the centre | identity survival (ORU, OCR, ReID) |
| fast motion | keep 1 frame out of 3 | larger displacements (Kalman, OCM) |
| scale change | progressive zoom up to ×1.8 | size and position change (Kalman, CMC) |

![The four test conditions on the same frame](assets/figures/stress_conditions.png)

## Results

*Reference run on a T4 GPU at 1920×1080. Your numbers may differ slightly, but the trends should hold.*

### MOT17-09, ideal case

| Tracker | MOTA | IDF1 | ID switches |
|---|---|---|---|
| ByteTrack | 0.656 | 0.574 | 34 |
| OC-SORT | 0.656 | 0.584 | 38 |
| **Deep OC-SORT** | 0.656 | **0.614** | 37 |

![Ideal case slide](assets/slides/23_ideal_case.jpg)

![MOT17-09 ideal case: MOTA, MOTP, IDF1 and ID switches per tracker](assets/figures/mot17_ideal_metrics.png)

### IDF1 change under stress (vs ideal)

| Condition | Deep OC-SORT | OC-SORT | ByteTrack |
|---|---|---|---|
| occlusion | −0.049 | −0.036 | −0.036 |
| fast motion | −0.016 | +0.006 | +0.017 |
| scale change | +0.071 | +0.064 | +0.032 |

![Ideal case vs stress tests](assets/slides/24_stress_tests.jpg)

<p align="center"><img src="assets/figures/occlusion_example.png" alt="Deep OC-SORT keeps the same ID before, during and after the occlusion band"><br><em>The same Deep OC-SORT track before, during and after the occlusion band: the ID survives.</em></p>

### Ablation: IDF1 gain from each Deep OC-SORT component

| Condition | ReID | CMC |
|---|---|---|
| ideal | +0.007 | +0.023 |
| occlusion | **+0.027** | +0.018 |
| fast motion | +0.007 | +0.003 |
| scale change | 0.000 | **+0.038** |

![Ablation slide](assets/slides/25_ablation.jpg)

<p align="center"><img src="assets/figures/component_gains.png" width="640" alt="IDF1 gain from ReID and CMC per condition"></p>

### Runtime (T4, 1920×1080)

| Stage | ms / frame | FPS (stage alone) |
|---|---|---|
| YOLO26 | 28.7 | 35 |
| ByteTrack | 4.7 | 212 |
| OC-SORT | 6.2 | 162 |
| Deep OC-SORT | 71.4 | 14 |
| Deep OC-SORT w/o ReID | 25.4 | 39 |
| Deep OC-SORT w/o CMC | 60.9 | 16 |

Full pipeline: ByteTrack and OC-SORT run at about 30 FPS (real time); Deep OC-SORT tops out around 10 FPS.

<p align="center">
  <img src="assets/figures/speed.png" width="49%" alt="Time per frame for detector and tracker">
  <img src="assets/figures/pareto_idf1_speed.png" width="45%" alt="Accuracy vs speed Pareto front">
</p>

### Overview dashboard

![IDF1 and ID switches for every condition and tracker](assets/figures/dashboard.png)

### Our flashmob video

![ID timeline per tracker on our video](assets/figures/video_id_timeline.png)

*Each line is one ID from birth to death. Ideally there would be one long line per person; the "staircase" of short lines shows people being re-assigned new IDs.*

![Typical errors, frame by frame](assets/slides/30_typical_errors.jpg)

### Key findings

![Conclusion](assets/slides/32_conclusion.jpg)

1. **MOTA measures the detector, IDF1 measures the tracker.** MOTA is identical for all three trackers; IDF1 separates them.
2. **Deep OC-SORT has the best IDF1 on MOT17-09 in all four conditions**, with uneven margins.
3. **Each component has "its" stress**: ReID helps under occlusion, CMC under scale change.
4. **Occlusion is the costliest perturbation** for every tracker.
5. **Image perturbations also affect the detector**: the zoom test *improves* scores because people become easier to detect.
6. **On our flashmob video, Deep OC-SORT shows no clear advantage**: ByteTrack creates fewer IDs (31 vs 33) and keeps longer tracks. Similar clothing makes appearance cues weak, and dance moves break the constant-velocity model.
7. **Cost**: ReID takes about 2/3 of Deep OC-SORT's time. CMC is the most cost-effective component.

## Limitations

- Single evaluation sequence (26 identities), single detector, common non-optimised hyperparameters.
- Synthetic perturbations are cleaner than real ones (no blur, no lighting change).
- No ground-truth annotation on our own video, so its metrics are proxies (IDs created, track length).
- Differences below about 0.02 IDF1 or 3 ID switches are within noise.

## Going further

- Annotate ~100 frames of the video (CVAT / Label Studio) to compute a real IDF1; add **HOTA** via `trackeval`.
- Evaluate on more MOT17 sequences and on MOT20 (dense crowds).
- Compare `yolo26n/s/m/l`, use tiling (SAHI) for small people, fine-tune on dancers.
- Run ReID only when IoU matching is ambiguous to cut cost.

## References

- Cao, J. et al. *Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking.* CVPR 2023.
- Maggiolino, G. et al. *Deep OC-SORT: Multi-Pedestrian Tracking by Adaptive Re-Identification.* ICIP 2023.
- Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV 2022.
- Bewley, A. et al. *Simple Online and Realtime Tracking.* ICIP 2016.
- Zhou, K. et al. *Omni-Scale Feature Learning for Person Re-Identification (OSNet).* ICCV 2019.
- Milan, A. et al. *MOT16: A Benchmark for Multi-Object Tracking.* arXiv 2016.
- [Ultralytics](https://github.com/ultralytics/ultralytics) · [BoxMOT](https://github.com/mikel-brostrom/boxmot) · [py-motmetrics](https://github.com/cheind/py-motmetrics)

## Team

RT5 Video Analysis project, INSAT, 2026/2027.

- **Meriem Melki**
- **Hanine Ben Amor**
- **Farah Ayeb**

The presentation is split into three parts: context and motion prediction, association and evaluation, and the practical part (experiments and results).
