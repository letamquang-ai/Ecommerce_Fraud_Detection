"""How the demo reaches the scorer: over HTTP when an API address is set, in-process otherwise."""
from __future__ import annotations

import json
import time

import httpx

from . import config as D

COLD_START_S = 90   # a sleeping free-tier service needs up to about a minute to answer


class ApiUnavailable(RuntimeError):
    pass


class HttpScorer:
    def __init__(self, url: str, transport: httpx.BaseTransport | None = None, cold_start: float | None = None):
        self.url = url.rstrip("/")
        self.cold_start = COLD_START_S if cold_start is None else cold_start
        self.http = httpx.Client(base_url=self.url, timeout=60, transport=transport)

    def wake(self) -> None:
        """Wait for the service to start. Hosts answer 502/503 or time out until it is up."""
        deadline = time.monotonic() + self.cold_start
        while True:
            try:
                if self.http.get("/health").status_code == 200:
                    return
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                raise ApiUnavailable(f"{self.url} did not answer within {self.cold_start:.0f} seconds")
            time.sleep(min(3, self.cold_start))

    def _call(self, method: str, path: str, **kwargs):
        try:
            response = self.http.request(method, path, **kwargs)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ApiUnavailable(f"{path} failed: {error}") from error
        return response.json()

    def score(self, transactions: list[dict]) -> list[dict]:
        out = []
        for start in range(0, len(transactions), D.MAX_BATCH):
            out += self._call("POST", "/score/batch", json={"transactions": transactions[start:start + D.MAX_BATCH]})
        return out

    def policy(self) -> dict:
        return self._call("GET", "/policy")

    def live_drift(self) -> dict:
        return self._call("GET", "/monitoring/live")


class LocalScorer:
    def __init__(self):
        # Loading the model libraries takes a small host many seconds, and the HTTP path never needs them.
        from .service import FraudService
        self.service = FraudService()

    def wake(self) -> None:
        pass

    def score(self, transactions: list[dict]) -> list[dict]:
        return self.service.score_many(transactions)

    def policy(self) -> dict:
        return self.service.policy

    def live_drift(self) -> dict:
        return self.service.live_drift()


def demo_transactions() -> list[dict]:
    return json.loads(D.DEMO_PATH.read_text(encoding="utf-8"))
