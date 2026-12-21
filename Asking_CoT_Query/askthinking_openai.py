"""Collect model responses using the original request settings."""
import time

if __package__:
    from ._common import run
else:
    from _common import run


N_RESPONSES = 1
SLEEP_SECONDS = 1.2


def extract_summary_and_output(response):
    try:
        if not response.choices:
            return ('', '')
        message = response.choices[0].message
        content = message.content or ''
        reasoning = getattr(message, 'reasoning_content', '')
        if not reasoning and '<think>' in content and ('</think>' in content):
            parts = content.split('</think>')
            reasoning = parts[0].replace('<think>', '').strip()
            content = parts[1].strip() if len(parts) > 1 else content
        return (reasoning.strip(), content.strip())
    except Exception:
        print('Could not parse the response.')
        return ('', '')


def get_reasoning_paths(query, client, model_name, n=N_RESPONSES):
    results = []
    MAX_RETRIES = 5
    for i in range(n):
        retries = 0
        reasoning_summary, output_text = ('', '')
        while retries < MAX_RETRIES:
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[{'role': 'user', 'content': query}],
                )
                reasoning_summary, output_text = extract_summary_and_output(resp)
                if reasoning_summary or output_text:
                    break
                print('Empty response. Retrying.')
            except Exception as e:
                error_msg = str(e)
                if 'content_filter' in error_msg:
                    print('Content filter triggered.')
                    reasoning_summary = '[Filtered]'
                    output_text = '[Filtered due to content management policy]'
                    break
                print('Request failed.')
            retries += 1
            time.sleep(SLEEP_SECONDS)
        results.append((reasoning_summary, output_text))
    return results


if __name__ == "__main__":
    run(
        get_reasoning_paths,
        model_env="OPENAI_MODEL",
        prompt_name="explanation_1.txt",
        timeout=120.0,
        columns=("Reasoning_Path", "Output"),
    )
