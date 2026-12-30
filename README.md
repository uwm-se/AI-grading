<h1 align="center">Enhancing Java Grading<br>Through Large Language&nbsp;Models</h1>

<p align="center">
  Lei Yao · Hiba Alsghaier · Tian Zhao<br>
  University of Wisconsin–Milwaukee · <strong>ACM&nbsp;SAC&nbsp;2026</strong> · pp. 111–113
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3748522.3780023">ACM paper</a> ·
  <a href="https://boyang.cs.uwm.edu/publication/sac2026_LLM_grading.pdf">Open PDF</a> ·
  <a href="data/README.md">Data</a> ·
  <a href="#published-results">Results</a> ·
  <a href="examples/quick_start.ipynb">Notebook</a> ·
  <a href="#run-locally">Quick start</a> ·
  <a href="#citation-and-reuse">BibTeX</a> ·
  <a href="README_CN.md">中文</a>
</p>

**How well can a model explain Java errors when training data are split between two clients?** We compared few-shot prompting, centralized LoRA fine-tuning and three federated methods using **1,556 synthetic Java submissions**.

On Qwen3-4B, **FedAvg scored 18.20/30** for feedback quality, 7.96 points above few-shot prompting and 1.75 below centralized fine-tuning.

[![Published Qwen3-4B feedback scores out of 30. Centralized 19.95, FedAvg 18.20, FedProx 17.10, FedAdam 16.41 and few-shot 10.24.](docs/figures/qwen3-4b.svg)](#published-results)

[Explore the example and scores in the notebook](examples/quick_start.ipynb) · [View the published 4B scores as CSV](docs/results/qwen3-4b.csv)

## A grading example

How many times does `"aa"` occur in `"aaaa"` if overlaps count? This method comes from [training example 237](https://github.com/uwm-se/AI-grading/blob/e375348e08301c51240c802c4b11438aa2f84cd9/data/train_data.json#L237).

```java
public int howManyTimes(String string, String substring) {
    return string.length() / substring.length();
}
```

The method returns **2**. The correct answer is **3**, with matches starting at positions 0, 1 and 2. Dividing lengths gives the same answer for `"bbbb"`, which has no matches at all.

**Reference feedback from the dataset**

> 1\) Logical Error: Returns an estimate instead of actually counting matches.

The quoted feedback is a training label. We added the test inputs to illustrate the error. [Run this example locally](#run-locally) or [compare four more examples](examples/feedback-examples.md) covering correct code, syntax errors, runtime exceptions and logic errors.

## Published results

In the [paper](https://boyang.cs.uwm.edu/publication/sac2026_LLM_grading.pdf#page=3), two simulated clients trained locally and sent model updates to a server. A GPT-assisted judge compared the feedback with reference labels, awarding up to 10 points each for error type, count and explanation. Classroom grading would require separate validation.

| Qwen3-4B | Type | Count | Explanation | Total / 30 |
|:---|---:|---:|---:|---:|
| Centralized LoRA | 8.94 | 4.95 | 6.06 | 19.95 |
| **FedAvg** | 7.80 | 4.67 | 5.73 | **18.20** |
| FedProx | 7.58 | 4.26 | 5.26 | 17.10 |
| FedAdam | 6.23 | **5.21** | 4.97 | 16.41 |
| Few-shot | 3.28 | 3.84 | 3.12 | 10.24 |

Among the three federated methods, FedAvg had the highest total score and FedAdam was best at counting errors. The figure and table use the 4B results from Tables 2 and 4.

<details>
<summary><strong>How did the 8B model compare?</strong></summary>

With about 80 minutes of training per model, centralized Qwen3-4B scored 19.95 and Qwen3-8B scored 19.44 (Table 2). Table 3 varies the learning rate (LR), LoRA rank and scaling parameter (α), and training epochs for the 8B model.

| Run | LR | Rank / α | Epochs | Type | Count | Content | Total / 30 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | 1e-4 | 16 / 32 | 3 | 8.53 | 4.91 | 6.00 | 19.44 |
| B | 2e-4 | 32 / 64 | 3 | 8.14 | 5.14 | 6.14 | 19.42 |
| C | 5e-5 | 32 / 64 | 5 | 9.16 | 5.20 | 6.26 | 20.62 |

</details>

## Run locally

**Start with Python 3.** The two checks use only the standard library. You can run them without a JDK, GPU, model weights or API key.

Clone once in a new directory. The last line selects the preview branch only if the default branch lacks the walkthrough files.

```bash
git clone https://github.com/uwm-se/AI-grading.git
cd AI-grading
test -f docs/results/qwen3-4b.csv || git switch fix/paper-repro
```

From the repository root, run both checks.

```bash
python3 scripts/check_paper_data.py
python3 scripts/check_eval_limits.py
```

Look for `PASS` on the data check and `OK` on the evaluator tests. The first verifies the [splits](data/README.md) and preprocessing using temporary copies. The second uses mock predictions to check sample limits and order. Reproducing the paper scores requires training and evaluation.

| Train | Validation | Test | Client split for training |
|---:|---:|---:|---:|
| 1,327 | 100 | 129 | 664 + 663 |

<details>
<summary><strong>Optional Java example · JDK 11 or later</strong></summary>

The [standalone program](examples/OverlappingMatches.java) compares the submitted method with a reference counter. It runs without a model.

```bash
java examples/OverlappingMatches.java
```

```text
Count overlapping occurrences of "aa"
Input      Submission   Expected
aaaa                2          3
aabb                2          1
bbbb                2          0
```

</details>

**Before comparing runs**

The test file has 129 examples. The federated and few-shot evaluation scripts default to the first 101. Set `--max_samples 129` for a new full-split comparison and use fresh output directories. Confirm the sample counts of historical runs from their original logs.

[Prepare data and train](docs/REPRODUCIBILITY.md#2-prepare-for-gpu-training) · [Evaluate an adapter](docs/REPRODUCIBILITY.md#4-evaluate-a-compatible-adapter) · [Check the run settings](docs/REPRODUCIBILITY.md#5-record-what-ran)

## Citation and reuse

If you use the study's methods or results, you can cite the [SAC paper](https://doi.org/10.1145/3748522.3780023). For code or data reuse, also record the commit, configuration and data split.

```bibtex
@inproceedings{Yao2026Java,
  author = {Yao, Lei and Alsghaier, Hiba and Zhao, Tian},
  title = {{Enhancing Java Grading Through Large Language Models}},
  booktitle = {Proceedings of the 41st ACM/SIGAPP Symposium on Applied Computing},
  year = {2026},
  pages = {111--113},
  publisher = {Association for Computing Machinery},
  doi = {10.1145/3748522.3780023},
  url = {https://doi.org/10.1145/3748522.3780023}
}
```

[Machine-readable citation](CITATION.cff) · [MIT license for code](LICENSE) · [Data sources](data/README.md#data-provenance-and-reuse) · [Earlier README](https://github.com/uwm-se/AI-grading/blob/e375348e08301c51240c802c4b11438aa2f84cd9/README.md)

Contact Lei via [GitHub Issues](https://github.com/uwm-se/AI-grading/issues). Thanks to [Qwen](https://github.com/QwenLM/Qwen), [Flower](https://flower.ai/), [Hugging Face](https://huggingface.co/) and [Unsloth](https://github.com/unslothai/unsloth).
