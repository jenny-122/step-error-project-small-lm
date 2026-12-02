import argparse
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


MODEL = "BAAI/bge-m3"
DATASET = Path("data/malrulelib/raw_data.csv")
OUTPUT = Path("data/embeddings/bge-m3.npz")
ID = "problem_hash"
ANNOTATION = "step_error_annotation"
METADATA = [ID, "template_id", "malrule_id"]
RECORD_FIELDS = ["problem_text", "correct_answer", "malrule_answer", "malrule_steps_concise"]


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def read_indexed_csv(path, columns):
    frame = pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False)
    if frame[ID].str.strip().eq("").any() or frame[ID].duplicated().any():
        raise ValueError(f"{path}: {ID} values must be nonempty and unique")
    return frame


def load_records(dataset, annotations, limit):
    records = read_indexed_csv(dataset, METADATA + RECORD_FIELDS + ["answers_differ"])
    records = records.loc[records["answers_differ"].str.lower().eq("true")]
    if annotations is not None:
        saved = read_indexed_csv(annotations, [ID, ANNOTATION])
        if saved[ANNOTATION].str.strip().eq("").any():
            raise ValueError(f"{annotations}: found a blank {ANNOTATION}")
        unknown = saved.loc[~saved[ID].isin(records[ID]), ID]
        if not unknown.empty:
            raise ValueError(f"{annotations}: unknown incorrect-response {ID} {unknown.iloc[0]!r}")
        records = records.merge(saved, on=ID, validate="one_to_one", sort=False)
    if limit is not None:
        records = records.head(limit)
    if records.empty:
        raise ValueError("no incorrect responses selected for embedding")
    return records


def clean_student_steps(trace):
    return [
        re.sub(r"\s*\(malrule\)", "", step, flags=re.IGNORECASE)
        for step in json.loads(trace)
        if not step.lstrip().lower().startswith("malrule:")
    ]


def full_record_text(row):
    problem, reference, answer, trace = row
    return "\n".join([
        f"Problem: {problem}",
        f"Reference answer: {reference}",
        f"Student answer: {answer}",
        "Student steps:",
        *clean_student_steps(trace),
    ])


def save_embeddings(output, arrays):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez(temporary, **arrays)
            temporary.close()
            temporary_path.replace(output)
        finally:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Embed MalRuleLib responses with BGE-M3.")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="MalRuleLib raw_data.csv")
    parser.add_argument("--annotations", type=Path, help=f"CSV with {ID} and {ANNOTATION}")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="destination .npz archive")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--limit", type=positive_int, help="maximum number of records to embed")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    try:
        records = load_records(args.dataset, args.annotations, args.limit)
        full_texts = [
            full_record_text(row)
            for row in records[RECORD_FIELDS].itertuples(index=False, name=None)
        ]
    except (OSError, ValueError) as error:
        parser.error(str(error))

    from sentence_transformers import SentenceTransformer

    from device import get_device

    model = SentenceTransformer(MODEL, device=str(get_device()))
    encode_options = {
        "batch_size": args.batch_size,
        "normalize_embeddings": True,
        "convert_to_numpy": True,
        "show_progress_bar": True,
    }
    arrays = {column: records[column].to_numpy(dtype=str) for column in METADATA}
    arrays["model"] = np.asarray(MODEL)
    arrays["full_record"] = model.encode(full_texts, **encode_options)
    if args.annotations is not None:
        arrays["step_error_annotation"] = model.encode(
            records[ANNOTATION].tolist(), **encode_options
        )
    save_embeddings(args.output, arrays)
    print(f"Saved {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
