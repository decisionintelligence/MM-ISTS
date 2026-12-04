# MM-ISTS

We introduce **MM-ISTS**, a multimodal-enhanced irregular time series forecasting model that integrates Multimodal Large Language Models (MLLMs) for prediction.

## Data Preparation

MM-ISTS supports two groups of irregular time series datasets. The first group includes four widely used ISTS forecasting benchmark datasets: `physionet`, `mimic`, `activity`, and `ushcn`. For these datasets, we follow the forecasting benchmark setting used by [ISTS-PLM](https://github.com/usail-hkust/ISTS-PLM).

The second group includes six multimodal irregular time series datasets from [Time-IMM](https://github.com/blacksnail789521/Time-IMM): `fnspid`, `clustertrace`, `gdelt`, `cesnet`, `repohealth`, and `epa_air`.

For `physionet` and `activity`, our code automatically downloads and processes the raw data.

For `ushcn`, following the [GRU-ODE-Bayes](https://github.com/edebrouwer/gru_ode_bayes/tree/master), we use the same preprocessed data `small_chunked_sporadic.csv` as the raw data. Place it under:

```text
data/ir_dataset/ushcn/raw/
```

For `mimic`, because of the [PhysioNet Credentialed Health Data License](https://physionet.org/content/mimiciii/view-dua/1.4/), users need to apply for access to the processed dataset from [MIMIC-III-Ext-tPatchGNN](https://physionet.org/content/mimic-iii-ext-tpatchgnn/1.0.0/). Place the downloaded `full_dataset.csv` under:

```text
data/ir_dataset/mimic/raw/
```

For Time-IMM datasets, download the processed data from [Time-IMM](https://github.com/blacksnail789521/Time-IMM) and place each dataset under `data/ir_dataset/<DatasetName>/processed/`.

Please place all datasets under `data/ir_dataset/`:

```text
data/ir_dataset/physionet/
data/ir_dataset/mimic/raw/full_dataset.csv
data/ir_dataset/activity/
data/ir_dataset/ushcn/raw/small_chunked_sporadic.csv
data/ir_dataset/FNSPID/processed/
data/ir_dataset/ClusterTrace/processed/
data/ir_dataset/GDELT/processed/
data/ir_dataset/CESNET/processed/
data/ir_dataset/RepoHealth/processed/
data/ir_dataset/EPA-Air/processed/
```

## Environment

Create a Python environment and install the dependencies:

```bash
conda create -n mmists python=3.9
conda activate mmists
pip install -r requirements.txt
```

The default MLLM backbone is Qwen2-VL-2B-Instruct. If internet access to Hugging Face is available, the code can load it directly with the model id:

```bash
export QWENVL_PATH=Qwen/Qwen2-VL-2B-Instruct
```

Alternatively, download it locally and point `QWENVL_PATH` to the local directory:

```bash
pip install -U huggingface_hub
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct \
  --local-dir ./Qwen/Qwen2-VL-2B-Instruct
export QWENVL_PATH=./Qwen/Qwen2-VL-2B-Instruct
```

DeepSeek-VL2-Tiny is also supported. Install the official DeepSeek-VL2 package and then use either a Hugging Face model id or a local model directory:

```bash
git clone https://github.com/deepseek-ai/DeepSeek-VL2.git
pip install -e ./DeepSeek-VL2
huggingface-cli download deepseek-ai/deepseek-vl2-tiny \
  --local-dir ./deepseek-vl2-tiny
export VLM_TYPE=deepseek-vl2
export DEEPSEEK_VL2_PATH=./deepseek-vl2-tiny
```

## Run with Scripts

Generate MLLM embeddings and run one experiment, using `activity` as an example:

```bash
bash scripts/generate_embeddings.sh activity 0
bash scripts/run_experiment.sh activity 0 1
```


For Time-IMM, `TEXT_MODE=template` is the default and uses the structured prompt. Set `TEXT_MODE=dataset_text` when generating embeddings and training to use the dataset's released historical text instead:

```bash
TEXT_MODE=dataset_text bash scripts/generate_embeddings.sh epa_air 0
TEXT_MODE=dataset_text bash scripts/run_experiment.sh epa_air 0 1
```

## Run with Python

Generate frozen MLLM embeddings:

```bash
python generate_dataset_embeddings.py \
  --dataset activity \
  --vlm_type qwenvl \
  --gpu 0 \
  --batch_size 32 \
  --history 3000 \
  --qwenvl_path Qwen/Qwen2-VL-2B-Instruct
```

Train and evaluate MM-ISTS with the generated embeddings:

```bash
python main.py \
  --dataset activity \
  --vlm_type qwenvl \
  --gpu 0 \
  --seed 1 \
  --epoch 100 \
  --batch_size 64 \
  --lr 1e-4 \
  --d_model 512 \
  --n_te_layer 3 \
  --n_st_layer 3 \
  --qbe_num_layers 3 \
  --history 3000 \
  --enable_embedding_preloaded True \
  --use_disk_loading True \
  --qwenvl_path Qwen/Qwen2-VL-2B-Instruct
```

The embeddings are saved under `dataset_embeddings/`. To reproduce the reported results, generate embeddings once for each dataset and run training with multiple seeds.
