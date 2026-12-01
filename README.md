# CMPST: Cross-Modal Prototype Self-Training

Code for *Cross-Modal Prototype Self-Training for Deploying Privacy-Preserved
Visible–Infrared Person Re-Identification*.

The method recovers a collapsed visible–infrared (VI) ReID model **at the receiving entity**,
using only that entity's unlabeled images and its enrolment list: infrared queries are clustered
into spherical prototypes, visible gallery images are assigned to the nearest prototype to build
one pseudo-label space shared by both modalities, and the last residual block, the bottleneck and
a new classifier are fine-tuned for a single epoch.

---

## 1. Scope of this repository

This repository contains the **adaptation stage only** — the part that runs at the target entity
after federated training has finished. It does not contain the federated source training.

`adaptation/tta_ei.py` imports four modules from the L2RW codebase released with
Jiang et al., *From Laboratory to Real World: A New Benchmark Towards Privacy-Preserved
Visible-Infrared Person Re-Identification* (CVPR 2025):

| module | provides |
|---|---|
| `model.py` | `embed_net`, the ResNet-50 based VI-ReID backbone |
| `data_manager.py` | `process_query_sysu`, `process_gallery_sysu`, `process_test_regdb`, `process_query_llcm`, `process_gallery_llcm` |
| `data_loader.py` | `TestData` |
| `eval_metrics.py` | `eval_sysu`, `eval_regdb`, `eval_llcm` |

Obtain that codebase first, then place `adaptation/tta_ei.py` and `figures/gen_retrieval_v2.py`
inside its `EI/` directory. All paths below are relative to that directory.

## 2. Repository layout

```
CMPST_repo/
├── adaptation/
│   └── tta_ei.py              # the adaptation stage (source / bn / shot / tent / self)
├── figures/
│   ├── gen_fig1_teaser.py     # Fig. 1  motivation bars (values from Tables 1 and 3)
│   ├── gen_fig2_jiang_style.py# Fig. 2  protocols and method overview
│   ├── gen_fig3_jiang_style.py# Fig. 3  t-SNE cubes and distance histograms
│   ├── gen_fig4_params.py     # Fig. 4  hyper-parameter sweep
│   ├── gen_fig5_retrieval.py  # Fig. 5  qualitative retrieval (local composition)
│   ├── gen_retrieval_v2.py    # Fig. 5  retrieval data (runs on the GPU machine)
│   └── l2rw_retrieval.png     # thumbnails used by Fig. 2
├── scripts/
│   ├── run_retrieval_v2.sh    # tmux launcher for gen_retrieval_v2.py
│   └── summarise.py           # mean ± std table from the JSON files
└── data/                      # datasets, not tracked (see Section 4)
```

## 3. Requirements

Python 3.9+, one CUDA GPU, and PyTorch with CUDA. Figure scripts additionally need matplotlib,
scikit-learn and Pillow.

```bash
pip install -r requirements.txt
```

## 4. Datasets

| Dataset | Content | Request / download |
|---|---|---|
| **SYSU-MM01** | Large-scale RGB–IR ReID benchmark, 6 cameras (4 RGB + 2 IR), indoor and outdoor scenes | <http://isee.sysu.edu.cn/project/RGBIRReID.htm> · <https://github.com/wuancong/SYSU-MM01> |
| **RegDB** | Visible + far-infrared dual-camera dataset, 412 identities, 10 images per identity per modality | <http://dm.dongguk.edu/link.html> · <https://opendatalab.com/OpenDataLab/RegDB> |
| **LLCM** | Low-light cross-modality benchmark | <https://github.com/ZYK100/LLCM> |

SYSU-MM01 and RegDB require submitting a request form; both links above are the official pages.
LLCM is released on its upstream repository — please follow the extraction instructions given there.

### 4.1 Directory layout expected by the code

Place the extracted data under `data/` in the L2RW root (a sibling of `EI/`):

```
L2RW/
├── EI/                        # code, including adaptation/tta_ei.py
├── data/
│   ├── SYSU-MM01/
│   │   ├── cam1/
│   │   ├── cam2/
│   │   ├── cam3/
│   │   ├── cam4/
│   │   ├── cam5/
│   │   └── cam6/
│   ├── RegDB/
│   │   ├── Thermal/
│   │   └── Visible/
│   └── LLCM/                  # as released upstream
└── results/
```

`tta_ei.py` resolves the datasets as `../data/<name>/`, which is why the layout above matters.
Trial splits (identity and camera lists) follow the L2RW protocol definition.

## 5. Running the adaptation

### 5.1 Modes

| `--mode` | what it does | role in the paper |
|---|---|---|
| `source` | evaluate the source checkpoint as-is | lower bound |
| `bn` | re-estimate BatchNorm statistics on the target, then evaluate | BN-only baseline |
| `shot` | spherical k-means per modality, no cross-modal assignment | SHOT-style baseline |
| `tent` | entropy minimisation on the BatchNorm affine parameters | TENT baseline |
| `self` | BN re-estimation **followed by** prototype self-training | ablation |
| `self_nobn` | prototype self-training only | **default setting of the paper** |

Two switches control the normalisation statistics used *during* self-training: `--bn_train all`
(refresh every BN layer, the default), `neck` (refresh the last block and the bottleneck only),
`frozen` (keep the source statistics everywhere).

### 5.2 Commands

The paper's default run: one epoch, learning rate 5e-4, batch size 64, `k_scale` 1.0, horizontal
flip on, all BN layers refreshed, 10 trials.

```bash
# RegDB, thermal queries against visible gallery
python tta_ei.py --dataset regdb --mode self_nobn \
    --epochs 1 --lr 5e-4 --batch_size 64 --k_scale 1.0 \
    --model_path ../results/margin_ei/models/ --resume adaptive_final.pth \
    --trials 10 --gpu 0 --out ../results/tta2/regdb_cmpst.json

# SYSU-MM01, all-search protocol
python tta_ei.py --dataset sysu --mode self_nobn \
    --epochs 1 --lr 5e-4 --batch_size 64 --k_scale 1.0 \
    --model_path ../results/margin_ei/models/ --resume adaptive_final.pth \
    --trials 10 --gpu 0 --out ../results/tta2/sysu_cmpst.json

# LLCM, within-modality retrieval
python tta_ei.py --dataset llcm --mode self_nobn \
    --epochs 1 --lr 5e-4 --batch_size 64 --k_scale 1.0 \
    --model_path ../results/margin_ei/models/ --resume adaptive_final.pth \
    --trials 10 --gpu 0 --out ../results/tta2/llcm_cmpst.json
```

`--model_path` points to the directory holding the federated source checkpoints, which the script
indexes by protocol (`R_L_to_S` for SYSU-MM01, `L_S_to_R` for RegDB, `R_S_to_L` for LLCM). For
baselines, change `--mode` and keep everything else; `--mode bn` ignores `--epochs`/`--lr`.

### 5.3 Outputs

`--out` writes one JSON file:

```json
{ "args": { ... }, "rows": [ { "trial": 0, "source_R1": 0.0567, "bn_R1": ..., "tta_R1": 0.2197, ... } ], "avg": { ... } }
```

All metrics are fractions in `[0, 1]`: Rank-1, Rank-10, mAP and mINP, computed on the features
actually used for retrieval. `--save_cmc` adds a `.cmc.json` with the full CMC curves;
`--save_feat` stores the features of eight shared identities for the t-SNE figure.

```bash
python scripts/summarise.py ../results/tta2/     # Markdown table, mean ± std over trials
```

## 6. Reproducing the figures

| Figure | Script | Input |
|---|---|---|
| Fig. 1 | `figures/gen_fig1_teaser.py` | none (values from Tables 1 and 3) |
| Fig. 2 | `figures/gen_fig2_jiang_style.py` | `figures/l2rw_retrieval.png` |
| Fig. 3 | `figures/gen_fig3_jiang_style.py` | `.feat.npz` from `--save_feat` |
| Fig. 4 | `figures/gen_fig4_params.py [frozen\|all]` | sweep JSONs from `--out` |
| Fig. 5 | `figures/gen_retrieval_v2.py` → `figures/gen_fig5_retrieval.py` | two-stage: GPU run, then local composition |

```bash
EI_DIR=~/L2RW/EI CONDA_ENV=torch GPU=0 bash scripts/run_retrieval_v2.sh
```

## 7. Notes on the protocol

- **No target labels anywhere.** The number of prototypes is set to the number of enrolled gallery
  identities, which the target entity knows by construction; nothing else is tuned on the target.
- **No source data, no server communication.** The adaptation reads the source checkpoint once and
  then uses only target images.
- **Trials are independent.** The model is reset to the source checkpoint at the start of every
  trial, so adaptation never carries over.
- **Camera rules follow each benchmark.** SYSU-MM01 is evaluated in the all-search setting with the
  same-camera gallery images removed; RegDB uses thermal queries against a visible gallery over its
  ten predefined splits; LLCM is evaluated within modality.

Please also cite the L2RW benchmark (Jiang et al., CVPR 2025) when using its federated
protocol or its source checkpoints.


No open-source license has been assigned to this code yet; please contact the authors before
redistributing it.
