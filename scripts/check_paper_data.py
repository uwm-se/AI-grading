"""Check the public SAC 2026 splits and preprocessing without a GPU or API call."""
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {"train": 1327, "valid": 100, "test": 129}
FIELDS = (("system", "system_prompt"), ("user", "user_prompt"), ("assistant", "feedback"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_source(path, expected):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            require(isinstance(obj, dict), f"{path.name}:{i} expected a JSON object")
            for _, field in FIELDS:
                value = obj.get(field)
                require(isinstance(value, str) and value.strip(), f"{path.name}:{i} invalid {field}")
            rows.append(obj)
    require(len(rows) == expected, f"{path.name}: expected {expected}, found {len(rows)}")
    return rows


def messages(rows):
    return [{"messages": [{"role": role, "content": row[key]} for role, key in FIELDS]}
            for row in rows]


def check_output(data, name, expected):
    actual = json.loads((data / name).read_text(encoding="utf-8"))
    require(actual == expected, f"{name} does not match the expected content and order")


def main():
    inputs = {k: ROOT / "data" / f"{k}_data.json" for k in COUNTS}
    rows = {k: read_source(inputs[k], n) for k, n in COUNTS.items()}
    print("Source examples:", {k: len(v) for k, v in rows.items()}, flush=True)

    # Diagnostic only. This literal prefix is a proxy for a task, not an annotated task ID.
    prompts = {k: {row["user_prompt"] for row in v} for k, v in rows.items()}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = len(prompts[a] & prompts[b])
        print(f"{a}/{b} identical user prompts: {overlap}")
        require(not overlap, f"{a}/{b} share identical user prompts")
    tasks = {k: {re.split("student code:", p, maxsplit=1, flags=re.I)[0].strip()
                 for p in prompts[k]} for k in prompts}
    print("Test requirement prefixes also in train:",
          len(tasks["test"] & tasks["train"]), "of", len(tasks["test"]))

    # Only the training and validation sets are available to the prep subprocess.
    with TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        for name in ("train", "valid"):
            shutil.copyfile(inputs[name], data / inputs[name].name)
        script = ROOT / "src" / "utils" / "data_preparation.py"
        result = subprocess.run([sys.executable, "-X", "utf8", str(script)], cwd=tmp, capture_output=True)
        if result.returncode:
            sys.stderr.buffer.write(result.stdout + result.stderr)
            raise SystemExit(result.returncode)

        train = messages(rows["train"])
        check_output(data, "new_train_data_message.json", train)
        check_output(data, "valid.json", messages(rows["valid"]))
        random.Random(42).shuffle(train)
        for i in (0, 1):
            check_output(data, f"client_{i}.json", train[i::2])
        for name in ("train", "valid"):
            require((data / inputs[name].name).read_bytes() == inputs[name].read_bytes(),
                    f"Preprocessing changed the {name} input")
    print("PASS: 1327 training, 100 validation, 129 test. Client sizes: 664 + 663.")


if __name__ == "__main__":
    main()
