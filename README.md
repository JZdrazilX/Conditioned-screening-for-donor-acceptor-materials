# Conditioned screening for donor–acceptor materials

Code for the paper **"An auditable decision framework for donor–acceptor materials screening"** (J. Zdražil, T. Hrivnák, M. Medveď, V. Snášel, M. Otyepka).

The workflow predicts 13 optical, electronic, redox and aggregation properties of a donor–acceptor pair, attaches uncertainty, local and global explanations, latent-neighbour support and retrieved literature to every prediction, and turns this fixed evidence record into a report and a ranked shortlist.

The data and trained checkpoints are archived at Zenodo: https://doi.org/10.5281/zenodo.25578082. The screening results and reports of the paper are in `main_results/`.

## Layout

| Path | Content |
|---|---|
| `e2e_pipeline/surrogate/codes/` | paired surrogate: data loader, model, training, explainability utilities |
| `e2e_pipeline/src/hybrid_pipeline/` | reporting pipeline: confidence score, retrieval, prompts (`prompting.py`), templates (`report_renderer.py`) |
| `e2e_pipeline/configs/` | pipeline settings and the report protocol |
| `e2e_pipeline/scripts/` | single-pair report, retrieval index, batch-screening functions (Pareto rule, compromise score) |
| `e2e_pipeline/llm/` | PDF extraction, chunking and QLoRA adaptation of the reporting model; `configs/train_long.yaml` holds the settings used in the paper |
| `configs/train_DFT_N.json` | training settings of the surrogate used in the paper |
| `scripts/` | launch scripts for training, explanations, screening, reports and figure panels |
| `analyses/model/` | splits, endpoint metrics, baselines, role exchange, descriptor–target relations |
| `analyses/confidence/` | validity of the confidence score, stability and decision value of the screen |
| `analyses/retraining/` | surrogates retrained with other seeds, on other data splits and with one input branch: code, training logs, evaluation files and tables |
| `analyses/model_choice/` | average of five surrogates and rankings with extra-trees predictions |
| `analyses/reporting/` | number and label check of the reports, retrieval test |
| `main_results/` | results reported in the paper: global explanations (validation pairs only), batch screen, 50 repeats, seven single-pair reports and output of the confidence analyses |
| `notebooks/` | plotting notebooks for Figs 2 and 3 |

## Setup

Python 3.11 or newer.

```bash
git clone https://github.com/JZdrazilX/Conditioned-screening-for-donor-acceptor-materials.git
cd Conditioned-screening-for-donor-acceptor-materials
pip install -r requirements.txt
```

Download `data_checkpoints_results.zip` from Zenodo and unpack it in the root of the repository. It adds `data/`, `checkpoints/`, `results/`, `corpus/` and the tables in `analyses/`.

`results/` in the Zenodo record holds an earlier variant of the screen, in which the global explanation background was computed from validation and test pairs. The paper uses the background from validation pairs only (`main_results/`) and reports the earlier variant as a control. `results/local_xai` is unchanged and used for Fig. 2.

Check the installation:

```bash
python e2e_pipeline/scripts/validate_setup.py --config e2e_pipeline/configs/project.yaml
```

## Reproducing the paper

All steps below run on a CPU. Training is faster on a GPU.

```bash
# 1. Train the surrogate (writes to runs/DFT_N; the trained model is already in checkpoints/DFT_N)
python scripts/train.py

# 2. Global explanations (Fig. 3), computed from the validation pairs
bash scripts/run_global.sh checkpoints/DFT_N/best_reg.pt data/Output-data-v2.dat out/global_xai

# 3. Local explanations for one pair (Fig. 2)
python scripts/run_local.py --ckpt checkpoints/DFT_N/best_reg.pt --data data/Output-data-v2.dat --out out/local_xai --pair 3 5

# 4. Batch screen of the 126 test pairs
python scripts/run_screen.py --ckpt checkpoints/DFT_N/best_reg.pt --data data/Output-data-v2.dat \
    --background main_results/global_xai/global_xai_background.json --out out/screen

# 5. The same screen repeated with 50 independent sets of dropout passes (Fig. 4d,e; reads and writes main_results/screen)
python scripts/mc_sd.py main_results/screen main_results/screen/dropout_sd_0.npz 0 50
python scripts/mc_stability.py

# The screen with another global background, for example the control with validation and test pairs
python scripts/rescreen.py main_results/screen results/global_xai/global_xai_background.json out/screen_control

# 6. Figure panels
python scripts/fig2.py results/local_xai out/figure2 A3_B5
python scripts/fig3.py main_results/global_xai out/figure3
python scripts/fig4_panels.py main_results/screen main_results/reports/d3_a5.json out/figure4
```

The analysis scripts are run from their own folder, in numerical order, for example `cd analyses/model && python 01_predict.py`. For the confidence analyses, run `python features.py det` and `python features.py mc 0 10` first. The output of the paper is in `main_results/analyses/`.

## Retrained surrogates

`analyses/retraining/eval/` holds the predictions and confidence terms of nine surrogates (five training seeds and four further data splits), and `runs/` holds the training logs of all 14 additional runs. With the Zenodo data unpacked, the tables are rebuilt with:

```bash
cd analyses/retraining && python summary.py && python seed_differences.py && python seed_exchange.py && python problem_size.py
cd ../model_choice && python compare_screen_properties.py && python ensemble.py
for s in 123 124 125 126 127; do python decision_extra_trees.py $s; done
```

To repeat a training run and its evaluation (settings of all runs in `jobs.txt`):

```bash
cd analyses/retraining
python train.py --variant full --split-seed 123 --seed 124 --run-name full_s124
python evaluate.py full_s124 runs/full_s124/best_reg.pt 123
```

The additional trained models are available from the corresponding author on request.

## Reports for single pairs

The reporting layer has two modes with identical predictions, confidence scores and rankings:

- **Deterministic mode.** Fixed templates write the whole report. It needs no language model and no GPU. The reports in the paper use this mode.
- **Language-model mode.** The adapted OLMo-3 model adds a short summary of the retrieved literature. If the generated text cannot be parsed, the templates take over.

```bash
# deterministic mode
python scripts/run_report.py main_results/screen out/reports d3_a5

# language-model mode (model files from Zenodo in e2e_pipeline/llm/LLM_state_dict/)
python e2e_pipeline/scripts/run_report.py --config e2e_pipeline/configs/project.yaml \
    --input e2e_pipeline/examples/pair_by_indices.example.yaml --output-md report.md --output-json report.json
```

## Literature corpus

The retrieval corpus was built from 15 published articles. Their text is protected by copyright and is not redistributed. `corpus/documents.csv` lists the articles with DOIs, and `corpus/chunks.csv` lists all 331 chunk identifiers with checksums. To rebuild the corpus, place the PDF files in a folder and run the scripts in `e2e_pipeline/llm/src/olmo_minimal/data/`; the pipeline expects the result at `e2e_pipeline/llm/data/corpus_chunks.jsonl`. Without the corpus, `scripts/run_report.py` writes the report without retrieved passages.

## Conventions

- Side A is the donor and side B the acceptor. Pair names give the monomer indices, for example `d3_a5`.
- State character: 1 = local excitation on the donor, 2 = charge transfer donor to acceptor, 3 = charge transfer acceptor to donor, 4 = local excitation on the acceptor.
- Principal split: monomer-disjoint, seed 123, with 57/17/2 monomers and 1,371/943/126 pairs for training, validation and test.

## Citation and licence

Please cite the paper and the Zenodo record (see `CITATION.cff`). The code is released under the MIT License.
