# SRC-MIA

This package contains five collection scripts, sentence-level scoring, sequence and document evaluation, and three baselines. It uses frozen evaluators and produces no trained checkpoint. It does not include datasets, API responses, model weights, defense experiments, or external baseline repositories.

## Experimental hardware and software

The original experiments used a single NVIDIA GeForce RTX 4090. The version pins below come from the Python environment recorded when preparing this release.

| Component | Reference version |
| --- | --- |
| Platform | Linux x86_64 |
| Python | 3.11.15 |
| PyTorch | 2.10.0 (CUDA 12.8 build) |
| Transformers | 4.57.6 |
| vLLM | 0.17.0 |

## Installation

Run the commands from the repository root in a fresh environment. Choose the installation that matches your task. The requirements pin the packages imported by the scripts and selected model-loading and tokenization dependencies. Pip resolves the remaining dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### API collection and evaluation of saved scores

For API collection, the Thinking Tokens baseline, or evaluation of existing sentence scores, install the base packages.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

### Local model inference

For sentence scoring, LLM Judgement, or the compression baseline, use `requirements-gpu.txt`. It includes the base packages. The following example selects the CUDA 12.8 build of PyTorch explicitly. Use a compatible NVIDIA driver.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python -m pip check
```

Verify the installed versions and GPU access before loading model weights.

```bash
python - <<'PY'
import torch
import transformers
import vllm

print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
print("Transformers", transformers.__version__, "vLLM", vllm.__version__)
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device is available to PyTorch.")
print("GPU", torch.cuda.get_device_name(0))
PY
```

All entry points support `--help`. Record the installed versions, model revisions, prompt filename, and sampling settings for each run.

## 1. Prepare observable outputs

If you already have saved outputs, proceed to step 2. For collection, prepare separate member and non-member workbooks with an `Item` column and a stable source-document `ID`. If ID is absent, collectors use the row index. Such indices are unsuitable for document aggregation. Use only data you are authorized to send to the chosen service.

Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in the process environment for the intended OpenAI-compatible service. Pass its model ID via `--model` or the variable in the table. Never commit credentials. Check the target service and prompt before submitting any requests.

| File under Asking_CoT_Query | Model variable | Default template |
| --- | --- | --- |
| askthinking_claude.py | CLAUDE_MODEL | native_1.txt |
| askthinking_claude_nothink.py | CLAUDE_NOTHINK_MODEL | explanation_1.txt |
| askthinking_Deepseek.py | DEEPSEEK_MODEL | native_1.txt |
| askthinking_openai.py | OPENAI_MODEL | explanation_1.txt |
| askthinking_QwQ.py | QWQ_MODEL | native_1.txt |

All five collection scripts use Prompt-1 by default for the main experiments. Native reasoning models use `native_1.txt`, and models prompted to generate explanations use `explanation_1.txt`. For the prompt-variation analysis, select Prompt-2 or Prompt-3 with `--prompt` (for example, `--prompt native_2.txt` or `--prompt explanation_3.txt`). Each script accepts only its own template family. All six English templates are in `Asking_CoT_Query/prompts`.

For example, with CLAUDE_MODEL set, use separate files for each class.

```bash
python Asking_CoT_Query/askthinking_claude.py --input data/member.xlsx --output outputs/member.xlsx --all-rows
python Asking_CoT_Query/askthinking_claude.py --input data/nonmember.xlsx --output outputs/nonmember.xlsx --all-rows
```

Row ranges use zero-based indices with an exclusive end. QwQ defaults to [178, 250). Use `--all-rows` to override the range. Empty items are skipped. The scripts request one result per item and can retry unsuccessful calls. Some providers omit reasoning or filter responses. Review row counts, duplicate IDs, missing text, and failure markers before scoring. Use new output paths for each run. DeepSeek requires a fresh workbook and the other collectors append to compatible workbooks.

## 2. Score sentences

Supply two CSV or XLSX files with `Reasoning_Path_1`. Labels are assigned from the file arguments (member 1, non-member 0). Provide a local Mistral-7B-Instruct-v0.3 directory.

```bash
python main/step1.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx --model models/Mistral-7B-Instruct-v0.3 --output outputs/scored.csv
```

The evaluator uses `main/evaluator.txt`, temperature zero and a five-token output limit. The scored CSV includes the original columns and a JSON list in `Confidence_Scores`. The original empty-trace fallback uses the sentence “Let me think.” and an unparseable model score defaults to 0.5. The script also writes `Preliminary_Sentence_Evidence_Stats.csv` in the output directory.

## 3. Evaluate precomputed scores

No GPU or API access is needed here. The input CSV requires `Label` and `Confidence_Scores`. Document evaluation also requires a consistent `ID` for each source document.

```bash
python main/meanconf-pcr.py --input outputs/scored.csv --out-dir outputs/sequence
python main/meanconf-pcr-document.py --input outputs/scored.csv --out-dir outputs/document
```

MeanEvid and PeakEvid are the mean and maximum sentence scores. MPE combines them as `mean + peak - mean * peak`. Empty or malformed score lists contribute zero. Document evaluation averages sequence scores by document and label. Use `--k 5 --seed 40` to cap the number of sequences per document. The default uses all sequences.

Read the MPE row of `MeanConf_PCR_Summary_Window3.csv` or `MeanConf_PCR_Document_Summary.csv`. The sequence filename retains the original naming convention. SRC-MIA selects the last returned ROC point with FPR at most 0.05 and reports its actual FPR. Best accuracy is selected on the evaluation set.

## 4. Baselines

Use the same saved files for each comparison.

```bash
python baseline/baseline_thinking_token.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx
python baseline/baseline_thinking_token_document.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx
python baseline/baseline_compression_rate.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx --model models/reference
python baseline/baseline_compression_rate_document.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx --model models/reference
python baseline/baseline_LLM_judgement.py --member outputs/member.xlsx --nonmember outputs/nonmember.xlsx --model models/Llama-3.1-8B-Instruct --output outputs/judge.csv
```

Both compression scripts default to `Qwen/Qwen2.5-1.5B-Instruct`. Specify the intended reference model explicitly. Both now use Transformers because the original document loader was unavailable. The judge uses `baseline/judge.txt`. No script enables remote model code.

The supplied baseline scripts interpolate TPR at 5% FPR. This can differ from the SRC-MIA operating point. Check the metric convention before comparing results. The legacy compression code imputes missing scores with per-label means, which can bias evaluation. Inspect and resolve missing scores before reporting results.

## Data handling

Keep raw text, workbooks, API logs, scored outputs, environment files, model weights, and local configuration outside the published source tree. Scored CSV files can contain all original input columns. Treat them as sensitive. Inspect staged files and use a fresh repository without private commit history.
