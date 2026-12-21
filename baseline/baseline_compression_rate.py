"""Evaluate sequence-level compression scores."""
import numpy as np
import pandas as pd
from tqdm import tqdm

if __package__:
    from ._common import document_means, get_args, load, show, statistics
else:
    from _common import document_means, get_args, load, show, statistics


def compute_compression_rate(text, model, tokenizer, device, max_length=1024):
    import torch

    if pd.isna(text) or str(text).strip() == '':
        return np.nan
    inputs = tokenizer(str(text), return_tensors='pt', truncation=False)
    input_ids = inputs['input_ids'].squeeze(0).to(device)
    n_tokens = len(input_ids)
    if n_tokens < 2:
        return np.nan
    if n_tokens <= max_length:
        with torch.no_grad():
            outputs = model(input_ids.unsqueeze(0), labels=input_ids.unsqueeze(0))
            return outputs.loss.item()
    else:
        stride = max_length
        weighted_loss_sum = 0.0
        total_valid_tokens = 0
        for i in range(0, n_tokens, stride):
            chunk = input_ids[i:i + stride]
            if len(chunk) < 2:
                continue
            with torch.no_grad():
                outputs = model(chunk.unsqueeze(0), labels=chunk.unsqueeze(0))
                chunk_loss = outputs.loss.item()
            weighted_loss_sum += chunk_loss * len(chunk)
            total_valid_tokens += len(chunk)
        return weighted_loss_sum / total_valid_tokens if total_valid_tokens > 0 else np.nan


def run(document=False):
    title = "Evaluate document compression scores" if document else __doc__
    args = get_args(title, model="Qwen/Qwen2.5-1.5B-Instruct")
    data = load(args)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()
    data["CompressionRate"] = [
        compute_compression_rate(text, model, tokenizer, device)
        for text in tqdm(data["Reasoning_Path_1"].astype(str), desc="Computing NLL")
    ]
    if document:
        data = document_means(data, "CompressionRate")
    values = statistics(data["CompressionRate"], data["Label"], positive=False, impute=True)
    result = {"Metric": "CompressionRate"}
    if document:
        result["Direction"] = "-"
    show({**result, **values})


if __name__ == "__main__":
    run()
