"""Compute sequence-level MeanEvid, PeakEvid and MPE metrics."""
import argparse
from pathlib import Path

from _evidence import evaluate, load_sequences, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    frame = load_sequences(args.input)
    summary = evaluate(frame)
    save(frame, args.out_dir / "MeanConf_PCR_Detailed_Scores_Window3.csv")
    save(summary, args.out_dir / "MeanConf_PCR_Summary_Window3.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
