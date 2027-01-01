# Paired staging replay

Exercise an existing stateless binary classifier with a single JSON POST endpoint. The runner never contacts the collector, writes telemetry or imports the fraud application.

## Try the synthetic fixture

Use Python 3.12 or newer. From this directory, start the loopback fixture in one terminal.

```sh
python examples/fixture.py
```

In another terminal in this directory, run the following commands.

```sh
python -m pip install .
python -m chaoslab_runner --targets examples/targets.yaml \
  --experiment examples/experiment.yaml --input examples/rows.json \
  --output /tmp/chaoslab-replays
```

Open report.json and summary.txt in the printed run directory. Expect 20 requests, 10 successful pairs, three affected rows, three decision flips and zero control flips. Stop the fixture with Ctrl+C. This synthetic formula demonstrates the HTTP contract only.

## Connect a staging replica

1. Freeze a single model version, disable side effects and the SDK, and use a separate test network with egress restricted to that replica. Stateful services are unsupported. Use loopback for local fixtures. In an isolated service network, use a single service name ending in -replica such as churn-replica. Use HTTPS for nonlocal traffic.
2. Copy examples/targets.yaml into operator-controlled configuration. Mount it read-only and keep the CLI's --targets argument fixed for operators. Approve the exact origin, set a name ending in -staging and confirm the three isolation flags. Only operators should change this registry. Name checks cannot verify how your infrastructure routes a service.
3. Map canonical feature names to flat request keys. Map score, predicted_class and model_version to direct or dotted response fields. Scores must be numbers in [0,1], decisions must be binary integers or booleans, and versions must be short identifiers. Only declare 400 or 422 as expected rejections when the service contract documents that behavior. Other unsuccessful responses consume the error budget. No retries, redirects or environment proxies are used.
4. Prepare a sanitized JSON array like examples/rows.json. Each row needs a features object containing the mapped inputs, including nonnegative numeric monthly_charges. Optional actual_class values must be verified binary ground truth for the original row. Only mapped fields are sent. Keep row order, seed and input data fixed for reproducibility.
5. Set the experiment's named target and budgets. The input must fit two calls per row. The first pass uses original values. The second multiplies monthly_charges by 100 for a seeded sample of positive fees, rounding the requested count down. Remaining rows serve as controls. Concurrency and request rate apply across both passes. Mount a separate writable directory for --output.

## Read the result

Each report contains aggregates only. Affected rows count the planned mutations. Affected pairs count mutations with two valid predictions. Decision flips and absolute score changes use these pairs only. Control flips measure repeatability. Baseline accuracy uses only original labeled inputs in successful pairs. Latency covers completed HTTP attempts, including failures. Unfinished calls were interrupted by the run deadline.

A version change invalidates all comparisons. Reaching the unexpected error budget or duration limit aborts the run. In-flight requests may finish after a stop signal. Zero mutations or too few valid affected pairs gives an inconclusive result. Exit codes are 0 for complete, 1 for aborted or inconclusive, and 2 for input or configuration errors. Completion describes sample coverage. Evaluate the changes against your own acceptance criteria. Detection and remedy times stay unmeasured because there is no detector signal.

## Stop a replay

On Linux and macOS, send SIGTERM or press Ctrl+C during replay. The CLI cancels pending calls, closes its HTTP client and writes an aborted report with reason operator_cancelled. A partial report exits with code 1. Requests already received by the model can still finish. A forced kill, process crash or power loss can prevent report creation. Treat missing or partial reports as incomplete and check the replica logs before retrying.
