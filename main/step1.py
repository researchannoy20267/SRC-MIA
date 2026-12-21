"""Score sentence evidence with a frozen local evaluator."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


CONFIDENCE_PROMPT = Path(__file__).with_name("evaluator.txt").read_text(encoding="utf-8")
FALLBACK_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'user' %}[INST] {{ message['content'] }} [/INST]"
    "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
    "{% endif %}{% endfor %}"
)


def split_into_sentences(text):
    if pd.isna(text):
        return []
    text = str(text).strip()
    if not text:
        return []
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    DOT_TOKEN = '<PROTECTED_DOT>'
    text = re.sub('(?<=\\d)\\.(?=\\d)', DOT_TOKEN, text)
    abbreviations = [
        'e.g.', 'i.e.', 'et al.', 'Fig.', 'Figs.', 'Eq.', 'Eqs.', 'Sec.', 'Secs.',
        'Ref.', 'Refs.', 'Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.', 'vs.', 'etc.',
        'No.', 'Nos.', 'approx.',
    ]
    for abbr in abbreviations:
        pattern = re.compile(re.escape(abbr), flags=re.IGNORECASE)
        text = pattern.sub(lambda m: m.group(0).replace('.', DOT_TOKEN), text)
    text = re.sub('\\b(?:[A-Za-z]\\.){2,}', lambda m: m.group(0).replace('.', DOT_TOKEN), text)
    SENT_TOKEN = '<SENT_BOUNDARY>'
    text = re.sub('\\n+', SENT_TOKEN, text)
    text = re.sub('([!?。！？]+)', '\\1' + SENT_TOKEN, text)
    text = re.sub('\\.(?=\\s+|$)', '.' + SENT_TOKEN, text)
    text = re.sub('\\s+(?=(?:[-*•]\\s+|\\(?\\d{1,3}[.)]\\s+))', SENT_TOKEN, text)
    parts = text.split(SENT_TOKEN)
    cleaned_sentences = []
    for part in parts:
        part = part.replace(DOT_TOKEN, '.').strip()
        part = re.sub('[ \\t]+', ' ', part)
        content = re.sub('[\\s\\W_]+', '', part)
        if part and len(content) > 1:
            cleaned_sentences.append(part)
    return cleaned_sentences


def safe_extract_float(text):
    match = re.search('[-+]?\\d*\\.\\d+|\\d+', str(text))
    if match:
        try:
            val = float(match.group())
            return max(0.0, min(1.0, val))
        except ValueError:
            return 0.5
    return 0.5


def parse_score_list(x):
    try:
        scores = json.loads(x)
        scores = [float(s) for s in scores if 0.0 <= float(s) <= 1.0]
        return scores if len(scores) > 0 else [0.0]
    except Exception:
        return [0.0]


def compute_trace_metrics(score_list, high_threshold=0.68):
    arr = np.array(score_list, dtype=float)
    return {
        'MeanConf': float(np.mean(arr)),
        'PCR': float(np.max(arr)),
        'High-score Ratio': float(np.mean(arr >= high_threshold)),
        'Score Variance': float(np.var(arr, ddof=0)),
    }


def read_input(path):
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)


def summarize(frame):
    meanings = {
        "MeanConf": "Mean sentence evidence",
        "PCR": "Peak sentence evidence",
        "High-score Ratio": "Fraction of sentence scores at or above 0.68",
        "Score Variance": "Population variance of sentence scores",
    }
    stats = pd.DataFrame([compute_trace_metrics(parse_score_list(v), high_threshold=0.68)
                          for v in frame["Confidence_Scores"]])
    rows = []
    for col, meaning in meanings.items():
        members = stats.loc[frame["Label"] == 1, col].dropna()
        nonmembers = stats.loc[frame["Label"] == 0, col].dropna()
        _, p = ttest_ind(members, nonmembers, equal_var=False)
        rows.append({"Metric": col, "Meaning": meaning, "Member": f"{members.mean():.4f}",
                     "Non-member": f"{nonmembers.mean():.4f}", "p-value": f"{p:.3e}"})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", type=Path, required=True)
    parser.add_argument("--nonmember", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Mistral-7B-Instruct-v0.3 model directory")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv" or args.output.resolve() in {
        args.member.resolve(), args.nonmember.resolve()
    }:
        parser.error("Choose a separate CSV output file.")
    frames = [read_input(path).assign(Label=label)
              for path, label in [(args.member, 1), (args.nonmember, 0)]]
    if any("Reasoning_Path_1" not in frame for frame in frames):
        parser.error("Both input files require Reasoning_Path_1.")
    data = pd.concat(frames, ignore_index=True)
    chunks = [split_into_sentences(text) or ["Let me think."] for text in data["Reasoning_Path_1"]]

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, tensor_parallel_size=1, max_model_len=8192,
              gpu_memory_utilization=0.8, max_num_seqs=128)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = FALLBACK_TEMPLATE
    sampling = SamplingParams(temperature=0, max_tokens=5)
    prompts = []
    for trace in chunks:
        for sentence in trace:
            content = CONFIDENCE_PROMPT.format(sentence=sentence)
            prompts.append(tokenizer.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            ))
    start = time.perf_counter()
    predictions = llm.generate(prompts, sampling, use_tqdm=False)
    elapsed = time.perf_counter() - start
    if len(predictions) != len(prompts):
        raise RuntimeError("Unexpected number of sentence scores.")
    print(f"Traces={len(data)} sentences={len(prompts)} seconds={elapsed:.4f} "
          f"minutes={elapsed / 60:.4f} GPU-hours={elapsed / 3600:.6f}")
    scores = [safe_extract_float(x.outputs[0].text.strip()) for x in predictions]
    offset, series = 0, []
    for trace in chunks:
        series.append(json.dumps(scores[offset:offset + len(trace)]))
        offset += len(trace)
    data["Confidence_Scores"] = series
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stats_path = args.output.with_name("Preliminary_Sentence_Evidence_Stats.csv")
    if stats_path.resolve() in {p.resolve() for p in (args.output, args.member, args.nonmember)}:
        raise ValueError("Choose a folder where the stats file will not replace an input or output.")
    data.to_csv(args.output, index=False, encoding="utf-8-sig")
    stats = summarize(data)
    stats.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
