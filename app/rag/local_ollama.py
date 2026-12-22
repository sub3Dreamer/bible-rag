import json
from http.client import HTTPConnection


def local_api(path, body=None, *, timeout=180):
    conn = HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Ollama request failed")
        return json.loads(response.read())
    finally:
        conn.close()
