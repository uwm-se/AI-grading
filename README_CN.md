<h1 align="center">Enhancing Java Grading<br>Through Large Language&nbsp;Models</h1>

<p align="center">
  Lei Yao · Hiba Alsghaier · Tian Zhao<br>
  University of Wisconsin–Milwaukee · <strong>ACM&nbsp;SAC&nbsp;2026</strong> · pp. 111–113
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3748522.3780023">ACM 论文</a> ·
  <a href="https://boyang.cs.uwm.edu/publication/sac2026_LLM_grading.pdf">开放 PDF</a> ·
  <a href="data/README.md">数据集</a> ·
  <a href="#批改示例">批改示例</a> ·
  <a href="docs/REPRODUCIBILITY.md">运行指南</a> ·
  <a href="#引用与复用">BibTeX</a> ·
  <a href="README.md">English</a>
</p>

**训练数据分散在两个客户端时，模型能把 Java 代码中的错误解释清楚吗？** 我们用 **1,556 条合成 Java 提交**，比较了少样本提示、集中式 LoRA 微调和三种联邦学习方法。联邦实验中，两个模拟客户端各用自己的样本训练，再由服务器汇总模型更新。

在 Qwen3-4B 上，**FedAvg 得到 18.20 分（满分 30 分）**，比少样本提示高 7.96 分，比集中式微调低 1.75 分。

[![论文中 Qwen3-4B 的反馈得分，满分 30 分。集中式微调 19.95，FedAvg 18.20，FedProx 17.10，FedAdam 16.41，少样本提示 10.24。](docs/figures/qwen3-4b-zh.svg)](#论文结果)

## 批改示例

如果允许重叠匹配，`"aaaa"` 中有几个 `"aa"`？下面的方法来自[训练集第 237 行](https://github.com/uwm-se/AI-grading/blob/e375348e08301c51240c802c4b11438aa2f84cd9/data/train_data.json#L237)。

```java
public int howManyTimes(String string, String substring) {
    return string.length() / substring.length();
}
```

代码返回 **2**，正确答案是 **3**。三个匹配的起点分别是 0、1、2。再把输入换成 `"bbbb"`，明明一次都没匹配到，代码仍会返回 2。这是因为它只计算了两个字符串的长度之比。

**数据集中的参考反馈原文**

> 1\) Logical Error: Returns an estimate instead of actually counting matches.

这条训练标签指出，程序只估算了次数，没有实际查找匹配，属于逻辑错误。上面的测试输入是为演示补充的。你可以[在本地运行示例](#本地运行)，也可以查看[另外四个教学示例](examples/feedback-examples.md)，比较正确代码、语法错误、运行时异常和逻辑错误。

## 论文结果

[论文](https://boyang.cs.uwm.edu/publication/sac2026_LLM_grading.pdf#page=3)使用 GPT 辅助评分，将模型给出的反馈与参考反馈对照。评估按错误类型、错误数量和解释内容三项打分，每项 10 分。这些分数衡量模型对合成提交的反馈质量，真实课堂评分还需单独验证。

| 方法 | 模型 | 错误类型 | 错误数量 | 解释内容 | 总分 / 30 |
|:---|:---|---:|---:|---:|---:|
| 集中式 LoRA 微调 | 4B | 8.94 | 4.95 | 6.06 | 19.95 |
| **FedAvg** | 4B | 7.80 | 4.67 | 5.73 | **18.20** |
| FedProx | 4B | 7.58 | 4.26 | 5.26 | 17.10 |
| FedAdam | 4B | 6.23 | **5.21** | 4.97 | 16.41 |
| 少样本提示 | 4B | 3.28 | 3.84 | 3.12 | 10.24 |

三种联邦方法中，FedAvg 总分最高，FedAdam 在错误数量上得分最高。图表采用论文表 2 和表 4 中的 4B 结果。

<details>
<summary><strong>8B 模型表现如何？</strong></summary>

论文表 2 中，两个模型各接受了约 80 分钟的集中式微调。Qwen3-4B 得到 19.95 分，Qwen3-8B 得到 19.44 分。论文表 3 另行比较了不同超参数对 8B 模型表现的影响。

| Qwen3-8B | 学习率 | LoRA 秩 / alpha | 轮数 | 类型 | 数量 | 解释内容 | 总分 / 30 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| A | 1e-4 | 16 / 32 | 3 | 8.53 | 4.91 | 6.00 | 19.44 |
| B | 2e-4 | 32 / 64 | 3 | 8.14 | 5.14 | 6.14 | 19.42 |
| C | 5e-5 | 32 / 64 | 5 | 9.16 | 5.20 | 6.26 | 20.62 |

</details>

## 本地运行

```bash
git clone https://github.com/uwm-se/AI-grading.git
cd AI-grading
```

**运行 Java 示例**　使用 JDK 11 或更高版本运行[示例程序](examples/OverlappingMatches.java)。它会对比原始提交与参考算法的结果，无需下载模型。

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

**检查数据与评估脚本**　这两个检查只需要 Python 3 标准库，可以独立于 Java 示例运行。

```bash
python3 scripts/check_paper_data.py
python3 scripts/check_eval_limits.py
```

第一个检查在临时目录中验证[数据划分](data/README.md)和预处理输出。第二个检查用模拟预测验证评估数量和样本顺序。两者在 CPU 上即可运行，无需 API Key。复现论文分数还需要完成训练和评估。

| 训练集 | 验证集 | 测试集 | 两个客户端的训练样本 |
|---:|---:|---:|---:|
| 1,327 | 100 | 129 | 664 + 663 |

**开展新实验时请注意**　测试集共有 129 条，联邦评估和少样本评估脚本默认取前 101 条。新实验如需全量比较，请统一设定 `--max_samples 129`，并用新目录保存结果。历史实验的实际评测数量请以原始日志为准。

[准备数据和训练](docs/REPRODUCIBILITY.md#2-prepare-for-gpu-training) · [评估适配器](docs/REPRODUCIBILITY.md#4-evaluate-a-compatible-adapter) · [核对实验设置](docs/REPRODUCIBILITY.md#5-record-what-ran)

## 引用与复用

如果你的研究使用了本文的方法或结果，可以引用这篇 [SAC 论文](https://doi.org/10.1145/3748522.3780023)。复用代码或数据时，也请记录实际使用的 commit、配置和数据划分。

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

[引用元数据](CITATION.cff) · [MIT 许可证](LICENSE) · [数据来源](data/README.md#data-provenance-and-reuse) · [旧版中文说明](https://github.com/uwm-se/AI-grading/blob/e375348e08301c51240c802c4b11438aa2f84cd9/README_CN.md)

如有问题，欢迎通过 [GitHub Issues](https://github.com/uwm-se/AI-grading/issues) 联系 Lei。感谢 [Qwen](https://github.com/QwenLM/Qwen)、[Flower](https://flower.ai/)、[Hugging Face](https://huggingface.co/) 和 [Unsloth](https://github.com/unslothai/unsloth)。
