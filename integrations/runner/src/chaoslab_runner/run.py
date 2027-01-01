import asyncio
import math
import random
import sys
from collections import Counter
from decimal import Decimal
from statistics import mean
from time import monotonic
from uuid import uuid4

import httpx

from .adapter import Result, predict
from .config import Experiment, Registry, Row


def _summary(plan, rows, selected, results, calls, stop, version):
    failures = Counter(r.error for r in results.values() if r.error)
    latency = sorted(r.elapsed_ms for r in results.values())
    changes = []
    controls = []
    correct = []
    pairs = 0
    if all(r.version in (None, version) for r in results.values()):
        for i, row in enumerate(rows):
            a, b = results.get((i, 0)), results.get((i, 1))
            if not a or not b or a.error or b.error:
                continue
            pairs += 1
            if row.actual_class is not None:
                correct.append(a.decision == row.actual_class)
            group = changes if i in selected else controls
            group.append((a.decision != b.decision, abs(b.score - a.score)))
    status = "aborted" if stop else "complete"
    if not stop and len(changes) < plan.min_affected_pairs:
        status = "inconclusive"
        stop = "too_few_affected_pairs" if selected else "no_affected_cases"
    return {
        "run_id": uuid4().hex,
        "target": plan.target,
        "model_version": version,
        "status": status,
        "reason": stop,
        "seed": plan.seed,
        "rows": len(rows),
        "calls_attempted": calls,
        "calls_unfinished": calls - len(results),
        "affected_rows": len(selected),
        "successful_pairs": pairs,
        "affected_pairs": len(changes),
        "decision_flips": sum(f for f, _ in changes),
        "control_flips": sum(f for f, _ in controls),
        "mean_absolute_score_change": mean(d for _, d in changes) if changes else None,
        "latency_p95_ms": latency[math.ceil(len(latency) * 0.95) - 1] if latency else None,
        "timeouts": failures["timeout"],
        "rejections": failures["rejected"],
        "failures_by_type": dict(failures),
        "baseline_labels": len(correct),
        "baseline_accuracy": mean(correct) if correct else None,
        "detection_time": "unmeasured",
        "remedy_time": "unmeasured",
    }


async def run(
    registry: Registry,
    plan: Experiment,
    rows: list[Row],
    *,
    transport=None,
    operator_stop: asyncio.Event | None = None,
):
    target = registry.resolve(plan.target)
    if not rows or 2 * len(rows) > plan.max_calls:
        raise ValueError("supply at least one pair and stay within the call limit")
    candidates = []
    for i, row in enumerate(rows):
        fee = row.features.get("monthly_charges")
        if (
            not target.request_fields.keys() <= row.features.keys()
            or type(fee) not in (float, int)
            or fee < 0
            or fee > sys.float_info.max / 100
            or not math.isfinite(fee * 100)
        ):
            raise ValueError("invalid or missing replay input")
        if fee:
            candidates.append(i)
    selected = set(
        random.Random(plan.seed).sample(
            candidates, int(len(candidates) * Decimal(str(plan.fraction)))
        )
    )
    results: dict[tuple[int, int], Result] = {}
    calls = errors = 0
    version = stop = None
    gate = asyncio.Lock()
    next_call = 0.0
    interval = 1 / target.requests_per_second

    async def record_dispatch(_request):
        # HTTPX prepares the request after admission. Slow preparation must not
        # consume the gap between this dispatch and the next one.
        nonlocal next_call
        next_call = monotonic() + interval

    async def send(i, arm, features, client):
        nonlocal next_call, version, calls, errors, stop
        async with gate:
            while (delay := next_call - monotonic()) > 0:
                await asyncio.sleep(delay)
            if operator_stop is not None and operator_stop.is_set():
                stop = stop or "operator_cancelled"
            if stop:
                return
            next_call = monotonic() + interval
            calls += 1
        result = await predict(client, target, features)
        results[i, arm] = result
        if result.version:
            version = version or result.version
            if version != result.version:
                stop = stop or "version_changed"
        if result.error and result.error != "rejected":
            errors += 1
            if errors >= plan.max_errors and not stop:
                stop = "error_budget"

    limits = httpx.Limits(max_connections=target.max_concurrency)
    timeout = httpx.Timeout(target.timeout_seconds, connect=min(2, target.timeout_seconds))
    async with httpx.AsyncClient(
        limits=limits,
        timeout=timeout,
        transport=transport,
        trust_env=False,
        follow_redirects=False,
        event_hooks={"request": [record_dispatch]},
    ) as client:
        interrupted = (
            asyncio.create_task(operator_stop.wait()) if operator_stop is not None else None
        )
        try:
            async with asyncio.timeout(plan.max_seconds):
                # Reserve error budget for every in-flight call, even under concurrency.
                for arm in (0, 1):
                    index = 0
                    while index < len(rows) and not stop:
                        end = min(
                            len(rows), index + min(target.max_concurrency, plan.max_errors - errors)
                        )
                        batch = []
                        for i in range(index, end):
                            features = rows[i].features.copy()
                            if arm and i in selected:
                                features["monthly_charges"] *= 100
                            batch.append(send(i, arm, features, client))
                        pending = asyncio.gather(*batch)
                        try:
                            if interrupted is not None:
                                await asyncio.wait(
                                    (pending, interrupted), return_when=asyncio.FIRST_COMPLETED
                                )
                                if interrupted.done():
                                    stop = stop or "operator_cancelled"
                                    break
                            await pending
                        finally:
                            if not pending.done():
                                pending.cancel()
                                await asyncio.gather(pending, return_exceptions=True)
                        index = end
        except TimeoutError:
            stop = stop or "duration_limit"
        finally:
            if interrupted is not None:
                interrupted.cancel()
                await asyncio.gather(interrupted, return_exceptions=True)
    return _summary(plan, rows, selected, results, calls, stop, version)
