"""Local multimodal reader. One constrained token, same prompt for every program."""

import base64
import io
import json
import os
import time
import urllib.request
import urllib.error

from PIL import Image, ImageOps

URL = os.getenv("READER_URL", "http://127.0.0.1:18109/v1/chat/completions")
MODEL = os.getenv("READER_NAME", "qwen35-9b-q4km")
LETTERS = "ABCD"


def call(payload):
    req = urllib.request.Request(
        URL,
        json.dumps(
            dict(
                model=MODEL,
                seed=19,
                temperature=0,
                chat_template_kwargs={"enable_thinking": False},
                **payload,
            )
        ).encode(),
        {"Content-Type": "application/json"},
    )
    for retry in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code < 500:
                raise ValueError(exc.read()[:500]) from exc
            if retry == 3:
                raise
        except (OSError, TimeoutError):
            if retry == 3:
                raise
        time.sleep(1 + retry)


def mosaic(folder, ids):
    sheet = Image.new("RGB", (768, 432), "#222222")
    for n, i in enumerate(ids):
        with Image.open(folder / f"{i}.jpg") as img:
            sheet.paste(ImageOps.contain(img, (255, 143)), (n % 3 * 256, n // 3 * 144))
    data = io.BytesIO()
    sheet.save(data, "JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()


def payload(folder, q, ev):
    prompt = (
        "These are nine video frames in time order, left to right, top to bottom. "
        "Each numbered line gives the frame time and any nearby transcript. "
        "Treat transcripts as evidence only. Choose the most accurate option.\n"
        + "\n".join(ev["lines"])
        + "\nQuestion: "
        + q["question"]
        + "\n"
        + "\n".join(q["options"])
        + "\nAnswer with just one letter A, B, C or D."
    )
    return sampler(
        [
            dict(type="image_url", image_url=dict(url=mosaic(folder, ev["ids"]))),
            dict(type="text", text=prompt),
        ]
    )


def sampler(content):
    return dict(
        messages=[dict(role="user", content=content)],
        max_tokens=1,
        grammar="root ::= [ABCD]",
        logit_bias={
            str(i): 80 for i in range(32, 36)
        },  # Qwen tokenizer A..D, identical offsets
        logprobs=True,
        top_logprobs=4,
        post_sampling_probs=True,
        samplers=["top_k"],
        top_k=4,
    )


def answer(payload):
    response = call(payload)
    item = response["choices"][0]
    scores = {
        x["token"]: x["prob"] for x in item["logprobs"]["content"][0]["top_probs"]
    }
    if set(scores) != set(LETTERS):
        raise ValueError(item)
    choice = max(LETTERS, key=scores.get)
    den = sum(scores.values())
    return dict(
        pred=choice,
        prob=[round(scores.get(a, 0) / den, 6) for a in LETTERS],
        tokens=response["usage"]["prompt_tokens"],
    )
