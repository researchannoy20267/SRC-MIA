"""Collect model responses using the original request settings."""
import time

if __package__:
    from ._common import run
else:
    from _common import run


N_RESPONSES = 1


def get_reasoning_paths(query, client, model_name, n=N_RESPONSES):
    results = []
    for i in range(n):
        reasoning_path = ''
        output = ''
        attempts = 0
        max_reasoning_retries = 3
        while attempts < max_reasoning_retries:
            attempts += 1
            try:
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
                for chunk in response:
                    if chunk.choices:
                        delta = chunk.choices[0].delta
                        delta_dict = delta.model_dump(exclude_unset=True)
                        if delta_dict.get('reasoning_content'):
                            reasoning_parts.append(delta_dict['reasoning_content'])
                        elif getattr(delta, 'model_extra', None) and delta.model_extra.get('reasoning_content'):
                            reasoning_parts.append(delta.model_extra['reasoning_content'])
                        if delta_dict.get('content'):
                            content_parts.append(delta_dict['content'])
                reasoning_path = ''.join(reasoning_parts).strip()
                output = ''.join(content_parts).strip()
                if not reasoning_path and '<think>' in output and ('</think>' in output):
                    parts = output.split('</think>')
                    reasoning_path = parts[0].replace('<think>', '').strip()
                    output = parts[1].strip() if len(parts) > 1 else ''
                if reasoning_path:
                    break
                else:
                    print('No reasoning text returned.')
                    time.sleep(1)
            except Exception as e:
                error_str = str(e)
                if 'content_filter' in error_str.lower():
                    print('Content filter triggered.')
                    reasoning_path = '[Filtered]'
                    output = '[The prompt or response was filtered by content management policy]'
                    break
                print('Request failed.')
                if '429' in error_str:
                    print('Rate limit reached.')
                    time.sleep(30)
                elif '401' in error_str:
                    print('Authentication failed.')
                    break
                else:
                    time.sleep(2)
        if not reasoning_path:
            print('No reasoning text returned.')
        results.append((reasoning_path, output))
    return results


if __name__ == "__main__":
    run(
        get_reasoning_paths,
        model_env="CLAUDE_NOTHINK_MODEL",
        prompt_name="explanation_1.txt",
        timeout=30.0,
        columns=("Reasoning_Path", "Output"),
    )
