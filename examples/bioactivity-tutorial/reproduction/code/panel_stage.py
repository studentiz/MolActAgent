"""Run the assay-specific first-stage MolActAgent method."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import re
from statistics import mean
import sys
import threading
from types import SimpleNamespace

from molactagent.assay_agent.site_evidence import build_site_block

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
BASE_URL = "http://127.0.0.1:3425/v1"
MODEL = "group/deepseek-free"
MAX_TOKENS = 16384
PANEL_TAG = re.compile(r"(?:BSLT16|CHEMBL[0-9]+):[0-9]+:panel:r[0-9]+_panel_a[0-9]+")


def request_hash(request: dict) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def prevent_network(event: str, _args: tuple) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Network access is disabled in offline reproduction.")


class ReplayClient:
    """Require an exact request hash for each recorded API reply."""

    model_name = MODEL
    throttle_count = 0

    def __init__(self, datasets: list[str]):
        self.client = SimpleNamespace(base_url=BASE_URL + "/")
        self.saved = {}
        for dataset in datasets:
            with gzip.open(ROOT / f"evidence/panel/{dataset}.jsonl.gz", "rt", encoding="utf-8") as handle:
                for line in handle:
                    entry = json.loads(line)
                    tag = entry["tag"]
                    if tag in self.saved or entry["call"]["tag"] != tag:
                        raise ValueError(f"Duplicate or mismatched archived call: {tag}")
                    self.saved[tag] = entry
        self.used = {}
        self.errors = []
        self.local = threading.local()
        self.lock = threading.Lock()

    def chat(self, **request):
        tag = request["tag"]
        with self.lock:
            self.local.call = None
            entry = self.saved.get(tag)
            fingerprint = request_hash(request)
            if entry is None or tag in self.used or entry["request_sha256"] != fingerprint:
                expected = entry["request_sha256"] if entry else "missing"
                message = f"Request {tag} differs or was repeated: expected={expected}, actual={fingerprint}"
                self.errors.append(message)
                raise ValueError(message)
            if entry["call"].get("response_model") != MODEL:
                message = f"Archived response route differs at {tag}."
                self.errors.append(message)
                raise ValueError(message)
            self.used[tag] = {
                "tag": tag, "request_sha256": fingerprint,
                "request": request, "call": entry["call"],
            }
            self.local.call = entry["call"]
            return entry["reply"]

    @property
    def last_call(self):
        return getattr(self.local, "call", None)

    @property
    def call_log(self):
        return [entry["call"] for entry in self.used.values()]

    @property
    def stats(self):
        return {"mode": "offline_replay", "replayed_calls": len(self.used)}

    def ping(self, **_settings):
        return {"ok": True, "mode": "offline_replay"}

    def verify(self):
        unused = set(self.saved) - set(self.used)
        if self.errors or unused:
            raise ValueError(f"Panel replay errors: {self.errors[:6]}. Unused calls: {sorted(unused)[:6]}.")


def make_recording_client(base_client, requests: dict, output: Path):
    """Persist new request and response evidence as each call returns."""
    lock = threading.Lock()

    class RecordingClient(base_client):
        def chat(self, **request):
            reply = super().chat(**request)
            tag = request["tag"]
            with lock:
                record = {
                    "tag": tag, "request_sha256": request_hash(request),
                    "request": request, "call": self.last_call, "reply": reply,
                }
                with (output / "live_requests.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                requests[tag] = record
            return reply

    return RecordingClient


def configure_panel(engine, *, adaptive: bool) -> None:
    original_aggregate = engine.aggregate_panel_results

    def quota(results, **options):
        result = original_aggregate(results, **options)
        if result is None or result.label != "inactive" or not results:
            return result
        if any(not PANEL_TAG.fullmatch((item.call or {}).get("tag", "")) for item in results):
            return result
        active = [item.confidence for item in results if item.parsed_ok and item.label == "active"]
        if len(active) >= 2:
            return replace(result, label="active", confidence=mean(active))
        return result

    engine.aggregate_panel_results = quota
    judge = engine.PairwiseReferenceJudge
    if adaptive:
        from collections import Counter

        original_select = judge.select_panel

        def select(records, query_idx, train_idx, n_per_class=4, **options):
            counts = Counter(records[index].label for index in train_idx)
            size = 2 if counts and min(counts.values()) <= 1 else n_per_class
            return original_select(records, query_idx, train_idx, n_per_class=size, **options)

        judge.select_panel = staticmethod(select)
    else:
        original_prompt = judge.build_panel_prompt

        def prompt(self, dataset, records, query_idx, train_idx, active_panel, inactive_panel):
            messages = original_prompt(
                self, dataset, records, query_idx, train_idx, active_panel, inactive_panel
            )
            references = list(dict.fromkeys(active_panel + inactive_panel))
            if not set(references) <= set(train_idx) or query_idx in train_idx:
                raise ValueError(f"Reference pool crosses the outer test fold for {dataset}/{query_idx}.")
            evidence = build_site_block(records[query_idx], records, references, query_idx)
            if evidence is not None:
                marker = "\nQUESTION\n"
                content = messages[1]["content"]
                if content.count(marker) != 1:
                    raise ValueError(f"Rooted evidence insertion point differs for {dataset}/{query_idx}.")
                messages[1]["content"] = content.replace(marker, f"\n{evidence[0]}\n{marker}", 1)
            return messages

        judge.build_panel_prompt = prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["standard", "assay_weighted"], required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_name = {"standard": "standard", "assay_weighted": "small_assay"}[args.engine]
    source = REPOSITORY / "molactagent" / "assay_agent" / "profiles" / source_name
    sys.path[:0] = [str(source / "method"), str(source), str(source / "scripts")]
    if not args.live:
        sys.addaudithook(prevent_network)

    import run_pairwise_llm as engine

    engine.ROOT = ROOT
    engine.MANIFEST = ROOT / "data/input_manifest.json"
    engine.MEASUREMENTS = ROOT / "data/measurements.json"
    engine.EXTRA = ROOT / "data/extra_references_disabled"
    if hasattr(engine, "DOCUMENTS"):
        engine.DOCUMENTS = ROOT / "data/documents"
    engine.ROUTE.update(
        api_key=os.environ["MOLACTAGENT_API_KEY"] if args.live else None,
        base_url=BASE_URL, model_name=MODEL, max_tokens=MAX_TOKENS,
    )
    configure_panel(engine, adaptive=args.engine == "assay_weighted")
    requests = {}
    if args.live:
        engine.LLMClient = make_recording_client(engine.LLMClient, requests, args.output)
    else:
        replay = ReplayClient(args.datasets)
        engine.LLMClient = lambda **_options: replay
    sys.argv = [
        str(engine.__file__), "--datasets", *args.datasets,
        "--panel-only", "--panel-size", "8", "--panel-repeats", "5",
        "--sidechain-evidence", "--force-panel-decision", "--one-fragment-cliff",
        "--halogen-deletion-view", "--stereo-gated-pair", "--max-workers", str(args.workers),
        "--output", str(args.output),
    ]
    try:
        engine.main()
        if not args.live:
            replay.verify()
    finally:
        records = requests if args.live else replay.used
        with gzip.open(args.output / "request_audit.jsonl.gz", "wt", encoding="utf-8") as handle:
            for _, record in sorted(records.items()):
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
