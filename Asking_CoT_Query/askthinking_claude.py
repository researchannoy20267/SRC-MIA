"""Collect model responses using the original request settings."""
import time

if __package__:
    from ._common import run
else:
    from _common import run


N_RESPONSES = 1
SLEEP_SECONDS = 1.2
MAX_RETRIES = 3
MAX_TOKENS = 2500


def extract_reasoning_and_output(message):
    reasoning = getattr(message, 'reasoning_content', '') or ''
    output = getattr(message, 'content', '') or ''
    reasoning = str(reasoning).strip()
    output = str(output).strip()
    if reasoning:
        return (reasoning, output, 'reasoning_content')
    if '<thinking>' in output and '</thinking>' in output:
        before, after = output.split('</thinking>', 1)
        reasoning = before.split('<thinking>', 1)[1].strip()
        output = after.strip()
        return (reasoning, output, 'thinking_tag')
    if '<think>' in output and '</think>' in output:
        before, after = output.split('</think>', 1)
        reasoning = before.split('<think>', 1)[1].strip()
        output = after.strip()
        return (reasoning, output, 'think_tag')
    return ('', output, 'no_reasoning')


def get_reasoning_paths(query, client, model_name, n=N_RESPONSES):
    results = []
    for i in range(n):
        attempt = 0
        success = False
        while attempt < MAX_RETRIES and (not success):
            attempt += 1
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": query},
                    ],
                    stream=False, max_tokens=MAX_TOKENS,
                )
                if not response.choices:
                    print('Empty response. Retrying.')
                    time.sleep(SLEEP_SECONDS)
                    continue
                choice = response.choices[0]
                message = choice.message
                finish_reason = getattr(choice, 'finish_reason', None) or 'unknown'
                reasoning, output, parse_mode = extract_reasoning_and_output(message)
                if finish_reason == 'length':
                    print('Output reached the token limit.')
                if reasoning:
                    results.append((reasoning, output, parse_mode, finish_reason))
                    success = True
                else:
                    print('No usable response.')
            except Exception as e:
                error_str = str(e)
                error_lower = error_str.lower()
                if 'content_filter' in error_lower or 'content policy' in error_lower or 'policy' in error_lower:
                    print('Content filter triggered.')
                    results.append(('[Filtered]', '[Filtered due to content policy]',
                                    'content_filter', 'content_filter'))
                    success = True
                    break
                if '401' in error_str or 'unauthorized' in error_lower:
                    print('Authentication failed.')
                    break
                if '429' in error_str or 'rate limit' in error_lower:
                    print('Rate limit reached.')
                    time.sleep(10)
                else:
                    print('Request failed.')
            if not success:
                time.sleep(SLEEP_SECONDS)
        if not success:
            results.append(('[No reasoning obtained]', '[No valid output obtained]', 'failed', 'failed'))
    return results


if __name__ == "__main__":
    run(
        get_reasoning_paths,
        model_env="CLAUDE_MODEL",
        prompt_name="native_1.txt",
        timeout=60.0,
        columns=("Reasoning_Path", "Output", "Parse_Mode", "Finish_Reason"),
        strip_input=True,
        include_index=True,
    )
