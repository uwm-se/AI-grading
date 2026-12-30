# Running the Java grading code

[Paper](https://doi.org/10.1145/3748522.3780023) · [Data and split notes](../data/README.md) · [Published results](../README.md#published-results)

The commands below use the repository root as the working directory. The two CPU checks validate data and evaluation bookkeeping. GPU training, API behavior and historical paper scores require separate validation.

## 1. Check the data and evaluators

Use Python 3. The checks need no third-party packages or JDK. For a fresh checkout, follow [Run locally](../README.md#run-locally). The [quick-start notebook](../examples/quick_start.ipynb) includes saved output for readers who want to inspect the data without installing anything.

```bash
python3 scripts/check_paper_data.py
python3 scripts/check_eval_limits.py
```

The data check reads the real files and gives the preprocessing script temporary copies of train and validation only. It checks the four generated files, message order, the seed-42 client partition and exact prompt overlap. The evaluator tests run the two command-line paths on synthetic rows with mocked dependencies. They check limits, case order, output paths and rejection of mismatched comparisons.

## 2. Prepare for GPU training

First inspect [requirements.txt](../requirements.txt). These are broad dependencies, including a Git install of Unsloth, not a tested lockfile. Match the CUDA driver, PyTorch build, Transformers, PEFT, TRL and quantization packages to your machine. Verify tokenizer chat template availability and review remote model code before running any script with `trust_remote_code=True`. Example for a fresh Linux environment with a compatible CUDA setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python src/utils/data_preparation.py
```

Check the device count before launching. The last step rewrites the four [derived files](../data/README.md#derived-data) in `data/`. It leaves all three public input files untouched. Use a separate checkout or choose fresh output directories when repeating an experiment.

## 3. Select one training path

These are entry points and defaults in the repository. Some settings vary across scripts. The YAML file in `configs/` is a reference, and the commands below use their Python settings. The older shell wrappers can advertise options that the underlying scripts ignore.

| Entry point | Current behavior |
|---|---|
| `python src/training/centralized_hf.py` | Qwen3-8B-Base by default, LoRA rank 16, alpha 32, 3 epochs. Uses the converted full train and validation files. Select the model and a fresh output directory in `CentralizedConfig` before a separate 4B run. The script explicitly chooses device 0. |
| `python src/training/centralized_unsloth.py` | Unsloth 8B path. Uses the raw JSONL files and its own hyperparameters. Check the script settings before comparing against HF. |
| `python src/training/federated_fedavg_fedprox.py` | Two 4B clients. The script assigns clients to GPUs, then aggregates their updates. FedAvg and FedProx run in sequence. See the initialization caveat below. |
| `python src/training/federated_fedadam.py --mode simulation` | Flower FedAdam simulation with two 4B clients. The simulation performs client fits sequentially. |

**Initialization check for new comparisons.** The current [training loop](../src/training/federated_fedavg_fedprox.py) applies updates to `base_model` in place and reuses that object in the method loop. Before a fresh head-to-head comparison, load the same initial adapter state independently for each method and verify it before round one. Check run logs to establish how the paper experiments were initialized.

**GPU scope.** The paper describes two A100 GPUs running separate clients. This is client parallelism. A single model trained by synchronized data-parallel workers would be a separate experiment. A simulation on one host with public data supplies no formal privacy guarantee.

## 4. Evaluate a compatible adapter

The federated evaluator expects Qwen3-4B-Base adapters in `java_error_federated_results/<method>/final_model/`. For a local generation check after training FedAvg, run the following command. This needs the GPU environment and model files. It skips the external judge.

```bash
python src/evaluation/evaluate_with_gpt.py --quick_test --adapter_path ./java_error_federated_results/fedavg/final_model
```

**Optional external scoring.** The commands below send generated and reference feedback to an external model and may incur charges. Use only permitted data. Load `OPENAI_API_KEY` securely in your environment. Keep keys and private submissions out of Git. Check cost and permissions before running. Use a fresh output directory for every new set of runs. Existing result files with matching names can be overwritten.

The test split contains 129 cases. Both scripts retain a default cap of **101** to preserve the previous behavior. The flag selects the first N rows, up to the available length. These example calls opt in to **129** for a new run. Only list methods with existing adapters. For a short pilot, choose a smaller count and another output directory in both commands.

```bash
python src/evaluation/evaluate_with_gpt.py --methods fedavg fedprox fedadam_flower --max_samples 129 --output_dir evaluation_results_new129
python src/evaluation/evaluate_fewshot.py --num_shots 4 --max_samples 129 --output_dir evaluation_results_new129
```

The few-shot comparison expects four-shot output and checks the ordered prompts and reference feedback across recognized files. It skips the combined table on mismatch. Check which methods actually produced files and verify the judge prompts, model versions and failed calls separately. A failed judge request can appear as a zero in the saved scores. The separate Unsloth evaluator has its own interface.

## 5. Record what ran

- Record the commit, model and tokenizer revisions, environment, CUDA devices, seed, hyperparameters and initial adapter state.
- Keep per-example results, counts, skipped or failed judgments and the exact judge prompt. Verify sample identities against original logs before making any claims about the number of cases used for the paper.
- Report a new run separately from the published tables. If testing generalization to unseen assignments, split by verified task identity and document a new split without replacing the released files.
