"""Run the document-level version of baseline_thinking_token."""
if __package__:
    from .baseline_thinking_token import run
else:
    from baseline_thinking_token import run


if __name__ == "__main__":
    run(document=True)
