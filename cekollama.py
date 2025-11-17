
import requests, json
endpoint = "http://localhost:11434"
url = endpoint.rstrip("/") + "/api/generate"
payload = {"model": "gemma:7b-instruct", "prompt": "Tes dari Windows", "stream": False}
r = requests.post(url, json=payload, timeout=60)
print("Status:", r.status_code)
print("Body:", r.text[:300])

