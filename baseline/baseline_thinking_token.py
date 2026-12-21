"""Evaluate the Thinking Tokens baseline at the sequence level."""
import re
from pathlib import Path

if __package__:
    from ._common import document_means, get_args, load, show, statistics
else:
    from _common import document_means, get_args, load, show, statistics


ENGLISH_PATTERN = '\\b(hmm|wait|so|therefore|now|however|maybe|since|i think|hold on|okay|appear|might|unclear)\\b'
CHINESE_PATTERN = Path(__file__).with_name("backtrack_zh.txt").read_text(encoding="utf-8")


def calculate_thinking_token_score(text):
    if not isinstance(text, str):
        return 0
    text = text.lower()
    return len(re.findall(ENGLISH_PATTERN, text)) + len(re.findall(CHINESE_PATTERN, text))


def run(document=False):
    args = get_args("Evaluate document thinking tokens" if document else __doc__)
    data = load(args)
    data["Thinking_Tokens"] = data["Reasoning_Path_1"].apply(calculate_thinking_token_score)
    if document:
        data = document_means(data, "Thinking_Tokens")
    values = statistics(data["Thinking_Tokens"], data["Label"], positive=False)
    show({
        "Metric": "Doc_Thinking_Tokens" if document else "Thinking_Tokens",
        "AUC": round(values["AUC"], 3),
        "TPR@5%FPR": round(values["TPR@5%FPR"], 3),
        "p-value": values["p_value"],
        "Mem_Mean": round(values["Member_Mean"], 2),
        "NonMem_Mean": round(values["NonMember_Mean"], 2),
    })


if __name__ == "__main__":
    run()
