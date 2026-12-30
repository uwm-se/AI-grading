# Data Directory

This directory contains the datasets for training and evaluating the Java error classification model.

## Dataset Structure

### Files

- `train_data.json`: Training dataset (JSONL format)
- `valid_data.json`: Validation dataset (JSONL format)
- `test_data.json`: Test dataset (JSONL format)

### Data Format

Each line in the JSON files contains a single example with the following structure:

```json
{
  "system_prompt": "Analyze the student's Java code...",
  "user_prompt": "Java code requirement: ... student code: ...",
  "feedback": "1) [Error Type] - explanation\n2) ..."
}
```

#### Fields:

- **system_prompt**: Instructions for the model on how to analyze the code
- **user_prompt**: Contains both:
  - The coding task requirements
  - The synthetic Java submission
- **feedback**: Expected output with error analysis
  - Format: Numbered list of errors
  - Each error specifies type (Syntax/Runtime/Logical) and explanation
  - Wording varies, including examples such as "Correct! No errors."

### Error Categories

1. **Syntax Error**: Code compilation errors
   - Example: Missing semicolons, type mismatches, undefined variables

2. **Runtime Error**: Errors that occur during execution
   - Example: NullPointerException, ArrayIndexOutOfBoundsException

3. **Logical Error**: Code runs but produces incorrect results
   - Example: Wrong algorithm, off-by-one errors, incorrect conditions

## Data Statistics

| Split | Number of Samples | Description |
|-------|------------------|-------------|
| Train | 1,327 | For model fine-tuning |
| Valid | 100 | For hyperparameter tuning |
| Test | 129 | For final evaluation |

These 1,556 records represent submissions. Multiple submissions can share the same assignment. The public splits contain no identical full `user_prompt` strings across splits. As a diagnostic, split the prompt at the first case-insensitive `Student code:` and trim the prefix. All 66 distinct test prefixes also occur in the training file. This text heuristic does not supply verified task IDs. An unseen-task experiment would require a separate grouped split.

## Derived data

From the repository root, run `python scripts/check_paper_data.py` for a temporary check or `python src/utils/data_preparation.py` to write these JSON arrays. Re-running preparation replaces only the four derived files below.

| Output under `data/` | Records | Use |
|---|---:|---|
| `new_train_data_message.json` | 1,327 | Full training set in source order for Hugging Face |
| `client_0.json` | 664 | Even positions in the seed-42 shuffle of training examples |
| `client_1.json` | 663 | Odd positions in that shuffle |
| `valid.json` | 100 | Converted validation set |

Each converted record contains `messages` with system, user and assistant content in that order. Preprocessing does not load the test file.

## Usage Example

```python
import json

# Load training data
with open('data/train_data.json', encoding='utf-8') as f:
    train_data = [json.loads(line) for line in f]

print(f"Number of training examples: {len(train_data)}")
print(f"First example: {train_data[0]}")
```

## Data provenance and reuse

As described in [Sections 3.1 and 3.2](https://boyang.cs.uwm.edu/publication/sac2026_LLM_grading.pdf), the assignment statements come from [Dataset678/humaneval-java](https://huggingface.co/datasets/Dataset678/humaneval-java). The authors used Sonnet 4.5 to generate candidate solutions, generated structured feedback and manually checked the records. The intended uses are research and education. Do not submit real student code to an external judge without authorization.

For reuse, identify the exact repository commit and split, credit the upstream tasks and see the [publication citation](../README.md#citation-and-reuse). The [original dataset notes](https://github.com/uwm-se/AI-grading/blob/e375348e08301c51240c802c4b11438aa2f84cd9/data/README.md) include the earlier dataset entry and license statement.

## License

This dataset is released under the MIT License.
