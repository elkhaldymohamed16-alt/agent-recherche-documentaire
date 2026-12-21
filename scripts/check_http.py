"""Essai de bout en bout via le port public Nginx."""

import json
import sys
import time
from urllib.request import Request, urlopen


def check(base):
    def read(path, data=None):
        body = json.dumps(data).encode() if data else None
        request = Request(
            base + path, data=body, headers={"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=15) as response:
            return response.read().decode()

    for attempt in range(30):
        try:
            h = json.loads(read("/health"))
            break
        except OSError:
            if attempt == 29:
                raise
            time.sleep(1)
    assert h["nb_documents"] == 5 and h["modele"] and h["routeur"]
    assert "/assets/app.js" in read("/")
    assert "/ask" in read("/assets/app.js")
    assert "body" in read("/assets/style.css")
    assert "/ask" in json.loads(read("/openapi.json"))["paths"]
    assert json.loads(read("/health?corpus=extended"))["nb_documents"] == 120
    for corpus, n in [("sample", 20), ("extended", 60)]:
        metrics = json.loads(read("/metrics?corpus=" + corpus))
        assert len(metrics) == 6 and all(m["nb_questions"] == n for m in metrics)
        for e in metrics:
            print(
                corpus,
                e["experience"],
                "R@3",
                e["recall_at_3"],
                "refus erronés",
                e["fausses_abstentions"],
            )
    r = json.loads(
        read("/ask", {"question": "Quelle autorité supervise la loi 09-08 au Maroc ?"})
    )
    assert r["citations"][0]["source"] == "03-conformite-loi-09-08-rgpd.md"
    r = json.loads(
        read(
            "/ask",
            {
                "question": "Quelle est la météo prévue demain à Casablanca ?",
                "mode": "hybrid",
            },
        )
    )
    assert r["abstention"] and not r["citations"]
    print("HTTP OK", base)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions désactivées")
    check(sys.argv[1])
