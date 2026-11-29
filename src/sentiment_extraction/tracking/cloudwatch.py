"""Mirror a local run's stdout/stderr to CloudWatch Logs, so local and SageMaker runs are audited in one place.

    with cloudwatch_tee(log_group, stream_name, region):
        ...  # everything printed is still shown on the console and is also shipped to CloudWatch

SageMaker jobs log to /aws/sagemaker/* on their own. Local pipeline runs use the Terraform-managed group
`tracking.cloudwatch_log_group`, one stream per run (stream name = run name, also tagged on the MLflow run).
Shipping failures are reported once and never break the run.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time
import traceback

MAX_BATCH_EVENTS = 1000
MAX_BATCH_BYTES = 900_000  # API limit is 1,048,576 incl. 26 bytes overhead per event
FLUSH_EVERY_S = 5.0


class _CloudWatchShipper:
    def __init__(self, log_group: str, stream: str, region: str):
        import boto3

        self.client = boto3.client("logs", region_name=region)
        self.group, self.stream = log_group, stream
        self.buffer: list[dict] = []
        self.lock = threading.Lock()
        self.broken = False
        self.client.create_log_stream(logGroupName=log_group, logStreamName=stream)

    def add(self, line: str) -> None:
        if self.broken or not line.strip():
            return
        with self.lock:
            self.buffer.append({"timestamp": int(time.time() * 1000), "message": line.rstrip("\n")[:250_000]})
            should_flush = len(self.buffer) >= MAX_BATCH_EVENTS
        if should_flush:
            self.flush()

    def flush(self) -> None:
        with self.lock:
            events, self.buffer = self.buffer, []
        while events and not self.broken:
            batch, size = [], 0
            while events and len(batch) < MAX_BATCH_EVENTS:
                n = len(events[0]["message"].encode()) + 26
                if batch and size + n > MAX_BATCH_BYTES:
                    break
                batch.append(events.pop(0)); size += n
            try:
                self.client.put_log_events(logGroupName=self.group, logStreamName=self.stream, logEvents=batch)
            except Exception as ex:  # never break the run because of logging
                self.broken = True
                sys.__stderr__.write(f"WARNING: CloudWatch logging stopped: {ex}\n")


class _Tee:
    def __init__(self, original, shipper: _CloudWatchShipper):
        self.original, self.shipper, self.partial = original, shipper, ""

    def write(self, text: str) -> int:
        self.original.write(text)
        self.partial += text
        *lines, self.partial = self.partial.split("\n")
        for line in lines:
            self.shipper.add(line)
        return len(text)

    def flush(self) -> None:
        self.original.flush()

    def __getattr__(self, name):  # isatty, encoding, fileno, ...
        return getattr(self.original, name)


@contextlib.contextmanager
def cloudwatch_tee(log_group: str, stream: str, region: str):
    """Tee stdout/stderr to CloudWatch for the duration of the block. Yields the console URL (or None)."""
    try:
        shipper = _CloudWatchShipper(log_group, stream, region)
    except Exception as ex:
        print(f"WARNING: CloudWatch logging disabled: {ex}", flush=True)
        yield None
        return

    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(out, shipper), _Tee(err, shipper)
    stop = threading.Event()

    def periodic():
        while not stop.wait(FLUSH_EVERY_S):
            shipper.flush()

    worker = threading.Thread(target=periodic, daemon=True)
    worker.start()
    url = (f"https://{region}.console.aws.amazon.com/cloudwatch/home?region={region}#logsV2:log-groups/log-group/"
           f"{log_group.replace('/', '$252F')}/log-events/{stream}")
    try:
        yield url
    except BaseException:
        shipper.add(traceback.format_exc())  # the failure itself must reach CloudWatch too
        raise
    finally:
        stop.set(); worker.join(timeout=2)
        for tee in (sys.stdout, sys.stderr):
            if isinstance(tee, _Tee) and tee.partial:
                shipper.add(tee.partial)
        sys.stdout, sys.stderr = out, err
        shipper.flush()
