"""Collect model responses using the original request settings."""
import time

if __package__:
    from ._common import run
else:
    from _common import run


N_RESPONSES = 1
SLEEP_SECONDS = 1.2
MAX_RETRIES_PER_RESPONSE = 3


def get_reasoning_paths(query, client, model_name, n=N_RESPONSES):
    results = []
    attempt_counts = [0] * n
    i = 0
    while i < n:
        if attempt_counts[i] >= MAX_RETRIES_PER_RESPONSE:
            print('No usable response.')
            results.append(('', ''))
            i += 1
            continue
        try:
            print('Requesting response.')
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": query},
                ],
                stream=True, max_tokens=3000,
            )
            reasoning_parts = []
            content_parts = []
            try:
                for chunk in response:
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                            reasoning_parts.append(delta.reasoning_content)
                        if hasattr(delta, 'content') and delta.content:
                            content_parts.append(delta.content)
            except Exception as stream_err:
                err_msg = str(stream_err).lower()
                if 'content_filter' in err_msg or 'policy' in err_msg:
                    print('Content filter triggered.')
                    reasoning_parts = ['[Filtered during generation]']
                    content_parts = ['[Policy Violation]']
                else:
                    raise
            reasoning = ''.join(reasoning_parts).strip()
            output = ''.join(content_parts).strip()
            if reasoning:
                results.append((reasoning, output))
                i += 1
            else:
                attempt_counts[i] += 1
                print('No reasoning text returned.')
        except Exception as e:
            error_str = str(e).lower()
            if 'content_filter' in error_str or 'policy' in error_str:
                print('Content filter triggered.')
                results.append(('[Filtered]', '[Request denied due to content policy]'))
                i += 1
                continue
            attempt_counts[i] += 1
            print('Request failed.')
        time.sleep(SLEEP_SECONDS)
    return results


if __name__ == "__main__":
    run(
        get_reasoning_paths,
        model_env="DEEPSEEK_MODEL",
        prompt_name="native_1.txt",
        timeout=None,
        columns=("Reasoning_Path", "Output"),
        strip_input=True,
        clean=True,
        text_id=True,
        replace_output=True,
    )
