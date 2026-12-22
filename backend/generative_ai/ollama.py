"""Local Ollama JSON API. No proxies, remote URLs, model pulls or redirects."""
import http.client
import json

MODEL = 'qwen2.5:3b'


def request(path, body=None, timeout=180):
    conn = http.client.HTTPConnection('127.0.0.1', 11434, timeout=timeout)
    try:
        conn.request('GET' if body is None else 'POST', path,
                     None if body is None else json.dumps(body),
                     {'Content-Type':'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            raise OSError(f'Ollama HTTP {response.status}')
        return json.loads(response.read(2_000_000))
    finally:
        conn.close()


def identify():
    models = request('/api/tags',timeout=5)['models']
    for model in models:
        if model['name'] == MODEL and not model.get('remote_host'):
            return dict(name=MODEL,digest=model['digest'],version=request('/api/version')['version'])
    raise OSError(f'Local {MODEL} unavailable')


def generate(system, prompt, schema, seed=42):
    reply = request('/api/chat', dict(model=MODEL, stream=False, format=schema,
        messages=[dict(role='system',content=system),dict(role='user',content=prompt)],
        options=dict(temperature=0.15,seed=seed,num_ctx=4096,num_predict=450)))
    if not reply.get('done') or reply.get('done_reason')=='length':
        raise ValueError('Incomplete generation')
    return json.loads(reply['message']['content'])
