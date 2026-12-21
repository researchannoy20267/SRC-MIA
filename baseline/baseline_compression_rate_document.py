"""Run the document-level version of baseline_compression_rate."""
if __package__:
    from .baseline_compression_rate import run
else:
    from baseline_compression_rate import run


if __name__ == "__main__":
    run(document=True)
