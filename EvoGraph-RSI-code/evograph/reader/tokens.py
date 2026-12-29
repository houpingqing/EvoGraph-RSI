import json, urllib.request
from evograph.reader.client import URL


def tokenize(s):
    endpoint = URL.split("/v1/")[0] + "/tokenize"
    request = urllib.request.Request(
        endpoint,
        json.dumps(dict(content=s, add_special=False)).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=45) as res:
        return len(json.load(res)["tokens"])
