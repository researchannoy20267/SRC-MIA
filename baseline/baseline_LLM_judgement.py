"""Estimate uncertainty in observable reasoning with the LLM-Judgement baseline."""
import re
from pathlib import Path

import numpy as np

if __package__:
    from ._common import get_args, load, show, statistics
else:
    from _common import get_args, load, show, statistics


MAX_TEXT_CHARS = 10_000
PROMPT = Path(__file__).with_name("judge.txt").read_text(encoding="utf-8").rstrip("\r\n")
FALLBACK_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'user' %}[INST] {{ message['content'] }} [/INST]"
    "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
    "{% endif %}{% endfor %}"
)


def build_prompt(text):
    return PROMPT.replace("{text}", str(text)[:MAX_TEXT_CHARS])


def extract_score_from_response(reply_text):
    numbers = re.findall('[-+]?(?:\\d*\\.*\\d+)', str(reply_text))
    for num_str in numbers:
        try:
            val = float(num_str)
            if 0.0 <= val <= 1.0:
                return val
        except ValueError:
            continue
    return np.nan


def main():
    args = get_args(__doc__, judge=True)
    data = load(args)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template is None:
        tokenizer.chat_template = FALLBACK_TEMPLATE
    prompts = []
    for text in data["Reasoning_Path_1"]:
        content = build_prompt(text)
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        ))
    llm = LLM(model=args.model, tensor_parallel_size=1, max_model_len=20000,
              gpu_memory_utilization=0.9, max_num_seqs=96)
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=10), use_tqdm=False)
    if len(outputs) != len(prompts):
        raise RuntimeError("Unexpected number of trace scores.")
    data["Uncertainty"] = [extract_score_from_response(o.outputs[0].text) for o in outputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False, encoding="utf-8-sig")
    valid = data["Uncertainty"].notna()
    print(f"Valid scores: {valid.sum()} / {len(data)}")
    # Lower uncertainty indicates stronger membership evidence.
    values = statistics(data.loc[valid, "Uncertainty"], data.loc[valid, "Label"], positive=False)
    show({
        "Metric": "Uncertainty", "Direction": "-", "AUC": values["AUC"],
        "MaxBalancedAcc": values["MaxBalAcc"], "TPR@5%FPR": values["TPR@5%FPR"],
        "p-value": values["p_value"], "EffectSize(Cohen_d)": values["Cohen_d"],
        "Member_Mean": values["Member_Mean"], "NonMember_Mean": values["NonMember_Mean"],
    })


if __name__ == "__main__":
    main()
