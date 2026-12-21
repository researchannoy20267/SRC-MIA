"""Shared configuration and workbook handling for the collection scripts."""
import argparse
import os
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from tqdm import tqdm


PROMPTS = Path(__file__).resolve().parent / "prompts"


def load_prompt(name):
    template = (PROMPTS / name).read_text(encoding="utf-8")
    if template.count("{query}") != 1:
        raise ValueError("Expected one query placeholder.")
    return template


def clean_cell(value):
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value).replace("\u2028", "").replace("\u2029", "").strip()
    return value


def append_row(record, path):
    if path.exists():
        book = load_workbook(path)
        sheet = book["Sheet1"]
        if [cell.value for cell in sheet[1]] != list(record):
            book.close()
            raise ValueError("Output columns do not match the existing workbook.")
    else:
        book = Workbook()
        sheet = book.active
        sheet.title = "Sheet1"
        sheet.append(list(record))
    try:
        sheet.append(list(record.values()))
        # Keep untrusted input and generated output as literal text in Excel.
        for cell, value in zip(sheet[sheet.max_row], record.values()):
            if isinstance(value, str):
                cell.data_type = "s"
        book.save(path)
    finally:
        book.close()


def run(generate, *, model_env, prompt_name, timeout, columns,
        start=0, end=None, strip_input=False, include_index=False,
        clean=False, replace_output=False, text_id=False):
    parser = argparse.ArgumentParser(description="Collect observable responses for an Excel input.")
    parser.add_argument("--input", type=Path, required=True, help="Workbook containing Item and optional ID")
    parser.add_argument("--output", type=Path, required=True, help="Local .xlsx file containing sensitive data")
    parser.add_argument("--model", default=os.environ.get(model_env), help=f"Model ID, or set {model_env}")
    parser.add_argument("--start", type=int, default=start, help=f"First row, inclusive (default {start})")
    parser.add_argument("--end", type=int, default=end, help=f"Last row, exclusive (default {end})")
    family = prompt_name.split("_", 1)[0]
    templates = [f"{family}_{number}.txt" for number in (1, 2, 3)]
    parser.add_argument("--prompt", choices=templates,
                        default=prompt_name, help=f"Prompt template (default {prompt_name})")
    parser.add_argument("--all-rows", action="store_true", help="Override the default row range")
    args = parser.parse_args()
    if args.all_rows:
        args.start, args.end = 0, None
    if not args.model:
        parser.error(f"Set {model_env} or specify --model.")
    if args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".xlsx":
        parser.error("Use a separate .xlsx output file.")
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        parser.error("Expected 0 <= start < end.")
    if replace_output and args.output.exists():
        parser.error("Use a fresh output workbook to avoid overwriting existing data.")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    base = os.environ.get("OPENAI_BASE_URL", "").strip()
    if not key or not base:
        parser.error("Set OPENAI_API_KEY and OPENAI_BASE_URL for the intended provider.")
    options = {} if timeout is None else {"timeout": timeout}
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=base, **options)
    template = load_prompt(args.prompt)
    frame = pd.read_excel(args.input)
    if "Item" not in frame:
        raise ValueError("Missing Item column.")
    selected = frame.iloc[args.start:args.end]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Selected {len(selected)} rows. Template: {args.prompt}")
    for idx, row in tqdm(selected.iterrows(), total=len(selected), desc="Processing"):
        item = "" if pd.isna(row["Item"]) else str(row["Item"])
        if strip_input:
            item = item.strip()
        if not item.strip():
            print(f"Skipping empty row {idx}.")
            continue
        item_id = row.get("ID", idx)
        record = {"Original_Index": idx} if include_index else {}
        record.update(ID=str(item_id) if text_id else item_id, Item=item)
        responses = generate(template.format(query=item), client, args.model)
        if not responses:
            continue
        for number, response in enumerate(responses, 1):
            if len(response) != len(columns):
                raise ValueError("Unexpected response format.")
            for col, value in zip(columns, response):
                record[f"{col}_{number}"] = value
        if clean:
            record = {k: clean_cell(v) for k, v in record.items()}
        append_row(record, args.output)
