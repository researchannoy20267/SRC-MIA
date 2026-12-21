"""Average sequence scores within documents and evaluate membership."""
import argparse
from pathlib import Path

from _evidence import evaluate, load_sequences, save


def aggregate(frame, k=None, seed=40):
    keys = ["ID", "Label"]
    if k is not None:
        if k <= 0:
            raise ValueError("k must be positive.")
        frame = frame.sample(frac=1.0, random_state=seed).groupby(keys, sort=False).head(k)
    return frame.groupby(keys, as_index=False).agg(
        MeanConf_Score=("MeanConf_Score", "mean"),
        PCR_Score=("PCR_Score", "mean"),
        Mean_PCR_Score=("Mean_PCR_Score", "mean"),
        Avg_Trace_Sentence_Num=("Trace_Sentence_Num", "mean"),
        Sequence_Count=("Label", "size"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, help="Maximum sequences per document (default: all)")
    parser.add_argument("--seed", type=int, default=40, help="Used only with --k")
    args = parser.parse_args()
    frame = load_sequences(args.input, document=True)
    docs = aggregate(frame, args.k, args.seed)
    summary = evaluate(docs, document=True)
    summary.insert(0, "K_SEQUENCES", args.k if args.k is not None else "ALL")
    summary.insert(1, "Random_Seed", args.seed)
    save(frame, args.out_dir / "MeanConf_PCR_Sequence_Scores_DocumentEval.csv")
    save(docs, args.out_dir / "MeanConf_PCR_Document_Scores.csv")
    save(summary, args.out_dir / "MeanConf_PCR_Document_Summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
