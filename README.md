# Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random

Code for the NeurIPS 2026 paper *Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random*.

**Copyright (c) 2026 CEA (Commissariat à l'énergie atomique et aux énergies alternatives)**

Aymen Bouguerra, Fabio Arnez, Alexandra Gomez-Villa, Chokri Mraidha<br>
Université Paris-Saclay, CEA-List

Project page: https://aymenbouguerra.github.io/Disentangling-the-Good-From-the-Bad-Quantization-Induced-Flips-Are-Not-Random/

This repository reproduces the numbers of Tables 1–4 and Figures 1, 2, 3 and 6 of the paper; each script prints the numbers of its table or figure. `fig2a_measured.py --out` also draws Fig. 9 (Appendix J), the measured counterpart of the Fig. 4(a) schematic, added in answer to questions at NeurIPS 2026.

## Setup

Tested with Python 3.11, CUDA 12.1 and PyTorch 2.5.1 on NVIDIA H100 / A100 GPUs (model outputs) and CPU nodes (scoring).

```bash
pip install -r requirements.txt
```

The bitsandbytes cells, the Hugging Face LLM / VLM cells and the scoring were run with transformers 5.14.1, bitsandbytes
0.49.2 and scikit-learn 1.9.0. Models and datasets come from `open_clip`, the Hugging Face Hub and torchvision. On machines
without network access, `DISFLIPS_CACHE` points to a torchvision dataset root and `CC3M_TAR` (with `CC3M_MODE=tar`) to a local
CC3M webdataset shard used as the CLIP QAT / calibration stream. The gradient-boosted heads (scikit-learn HGB) give identical
outputs for the same library versions and OpenMP thread count (`OMP_NUM_THREADS`).

## Layout

- `src/`: cell generators and the detection features, run unchanged; `reproduce/run_patched.py` and the
  `reproduce/gen_*_offline.py` wrappers substitute their data locations at run time and print every substitution.
- `feature_bank/`: the feature bank of the gate (paper appendix *Upgraded feature bank*): `bank_blocks.py` (confidence,
  rank-K spectral readouts, cached-V_b and live-M_b blocks), `bank_mq_only.py` (M_q-only rank-emergence block),
  `bank_prototypes.py`, `bank_emergence.py` (T3 blocks).
- `reproduce/`: scorers, table builders and the step list `tasks.json`.
- `experiments/`: generators of the deployment cells (Table 4, zero-shot classification included) and of the Table 1 LLM /
  Gen-VLM cells (`table1_llm_vlm/`).

A *cell* is one `.npz` per model × dataset × quantizer, holding the features, logits and predictions of the full-precision and
the quantized model. Each entry of `reproduce/tasks.json` is one generation or scoring step (label, expected outputs, command,
environment, estimated time); `run_tasks.py` runs entries from `reproduce/` and skips those whose outputs exist:

```bash
cd reproduce
python run_tasks.py --list                                       # every step and its status
python run_tasks.py --only '^grid_ViT_B_16_openai_eurosat_w8a8$'  # one step
python run_tasks.py --only '^grid_'                               # a group of steps
```

Steps of one group are independent once their inputs exist, so a group can be spread over a job scheduler.

## Reproducing the paper

All commands run from `reproduce/`.

**Cells of the CLIP grid** (5 backbones × 10 datasets, W8A8 light QAT; used by Figs. 1 and 6 and Tables 1, 2 and 3):

```bash
python run_tasks.py --only '^grid_'      # grid cells; ImageNet-1k / -100 of the OpenAI B/32, B/16 at QAT lr 5e-6 (grid_in1k_lr5_*);
                                         # DFN-B/16 with QuickGELU, the activation its weights were trained with (grid_dfn_qg_*)
```

**Table 1 and Fig. 6** (Dis AUC by family; per-backbone grid):

```bash
python run_tasks.py --only '^(score_grid|merge_grid)'                 # feature-bank scores of the grid -> results/scores_bank/grid_final
python run_tasks.py --only '^(fullft_|families_)'                     # Full-FT ResNet-50 / ViT-B/16 cells, pooled scores
# LLM / Gen-VLM cells (W8A8 + 100-step wikitext-2 QAT; LLaVA-1.5-7B needs an 80 GB GPU)
G=../experiments/table1_llm_vlm; export OUT_BASE=$PWD/cells_llm_vlm OUT_DIR=$PWD/cells_llm_vlm/data
N_QS=3500 BATCH=16 python run_patched.py $G/gen_arc_qwen.py           # ARC-Easy + ARC-Challenge test, 4 choices
N_QS=3500 BATCH=8 python run_patched.py $G/gen_arc_llama.py
N_VAL=1000000 python run_patched.py $G/gen_triviaqa_qwen.py           # every TriviaQA rc.nocontext validation question
PHASE=all N_QS=3088 BATCH=4 python run_patched.py $G/gen_ai2d_llava.py
N_VAL=1000000 python run_patched.py $G/gen_okvqa_qwenvl.py            # every OK-VQA val2014 question
for h in qwen25_1p5b_base qwen25vl_3b; do LM_HEAD_CACHE=lm_head_cache python $G/cache_lm_head.py $h; done
python families_llm_vlm.py cells_llm_vlm/data lm_head_cache results/families_llm_vlm
python families.py results/scores_bank/grid_final results/families_llm_vlm/families_llm_vlm.json results/families/vit.json results/families/cnn.json
```

`families.py` prints the rows of Table 1 and the per-backbone means behind Fig. 6. `families_llm_vlm.py` scores the LLM and
Gen-VLM cells with the per-configuration spectral evaluators and with the feature bank, one feature set per row, and Table 1
prints the row with the higher T1 mean. The ViT-B/16 row pools its three cells with
a cell indicator (`BANK=bank`); the ResNet-50 row is the mean of its three per-cell scores. Those six Full-FT cells are fixed by
step `families_fullft_cells` (GTSRB from the 1,000-step QAT recipe, CIFAR-10 and EuroSAT from the listed repeat draws). For the
ResNet-50 row this code gives 0.719 / 0.712 / 0.764, above the values printed in the paper (0.683 / 0.692 / 0.707).

**Table 2** (flip detection; mean over the canonical pool and four repeat draws):

```bash
python run_tasks.py --only '^(det_|detection_)'
python detection.py results/detection/{canon,d1,d2,d3,d4}.txt
```

**Table 3** (accuracy gain on the 50 CLIP cells): the grid cells as generated by the `grid_` steps, with the four OpenAI
ImageNet cells taken from `cells_grid_in1k_lr5/` (the DFN-B/16 cells are those of `cells_grid/`):

```bash
mkdir -p results/gains
for c in $(ls cells_grid/*_w8a8.npz | grep -v stl10); do
  n=$(basename "$c"); [ -e cells_grid_in1k_lr5/$n ] && c=cells_grid_in1k_lr5/$n
  python gains_cell.py "$c" > results/gains/${n%.npz}.json
done
python gains.py results/gains tab_gains.tex   # compute-overhead row: gate_flops.py
```

**Table 4** (production quantizers). Cells, by family (write or link every cell into `reproduce/cells_deployment/` under the file
name listed in `reproduce/deployment_cells.txt`):

- CLIP-B/32 GPTQ / SmoothQuant / AWQ and CLIP bitsandbytes-INT8 on GTSRB: steps `'^deploy_'`.
- CLIP-B/16 GPTQ and rotation + GPTQ / RTN on GTSRB: `../experiments/gen_clip_rot_gptq.py` (`--arms norot_gptq rot_gptq
  rot_rtn`, `--rot hadamard|spinquant|random`, `--bits 8 6`, `ABITS=8` for W4A8).
- CLIP B/16, B/32, L/14 under NVIDIA TensorRT Model Optimizer recipes: `../experiments/gen_clip_modelopt.py --model
  b16|b32|l14 --eval-datasets gtsrb`.
- ResNet-50 / ViT-B/16 Full-FT QAT: steps `'^fullft_v1000_'`; the same backbones under TensorRT Model Optimizer:
  `../experiments/gen_ff_modelopt.py --backbone r50|vit --dataset gtsrb --seed 0`.
- LLM / VLM zero-shot classification: `../experiments/deploy_cells/gen_zeroshot_cls.py` (`MODEL`, `TASK`; W8A8 QAT),
  `gen_zeroshot_cls_bnb.py` (bitsandbytes-INT8), `gen_qwen2vl_modelopt.py` (Qwen2-VL-2B under TensorRT Model Optimizer);
  then `python make_bank_cells.py cells_deployment <cell.npz> ...` writes them in the form the bank reads.

```bash
mkdir -p results/deployment
while IFS== read -r label cell; do python deployment_gate.py "$label=$cell" > results/deployment/$label.tsv; done < deployment_cells.txt
python deployment.py results/deployment tab_deploy.tex
```

**Fig. 1** (pooled B/16 flips; margin, emergence rank, confidence and spectral scores):

```bash
python fig1_teaser.py cells_grid
```

**Fig. 2** (good / bad flips and flip share per dataset): the nine CLIP-B/16 grid cells and four LLM / VLM cells (OK-VQA
Qwen2.5-VL-3B, AI2D LLaVA-1.5-7B, TriviaQA Llama-3.2-3B, ARC Qwen2.5-1.5B; W8A8 QAT).

```bash
python run_tasks.py --only '^fig2_'
python fig2_flips.py cells_grid cells_fig2/data
```

**Fig. 3** (signed energy change per rank band vs isotropic noise):

```bash
python run_tasks.py --only '^fig3_cell$'
python fig3_spectrum.py cells_fig3/clip_ViT_B_16_openai_cifar10_s0_ptq_w8a8.npz
```

**Fig. 9, the measured Fig. 4(a)** (Appendix J of the paper and Appendix A of the project page, added in answer to questions
during the exchanges at NeurIPS 2026; Fig. 4(a) itself is a schematic): feature variance and quantization
error along the principal directions, and their SNR, averaged over datasets: min-max PTQ (the Fig. 3 generator on four datasets)
and nine CLIP-B/16 grid cells (QAT: the eight non-ImageNet datasets of Fig. 2 and STL-10). Prints the SNR per rank band and the rank from which the error stays above
the variance; `--out` also draws the figure.

```bash
python run_tasks.py --only '^(fig3_cell|fig2a_ptq_.*|grid_ViT_B_16_openai_(cifar10|cifar100|eurosat|fashionmnist|flowers|gtsrb|pets|stl10|svhn)_w8a8)$'
python fig2a_measured.py cells_fig3 cells_grid --out fig2a_measured.pdf
```

## Citation

```bibtex
@inproceedings{bouguerra2026disentangling,
  title     = {Disentangling the Good From the Bad: Quantization-Induced Flips Are Not Random},
  author    = {Aymen Bouguerra and Fabio Arnez and Alexandra Gomez-Villa and Chokri Mraidha},
  booktitle = {NeurIPS},
  year      = {2026}
}
```

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
