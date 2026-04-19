#!/usr/bin/env python3
"""Async HTTP demo for the ensemble f(x) = (2x + 3)^2."""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor


SERVER_URL = "http://localhost:8000"


def infer(model_name: str, vector: list[float]) -> list[float]:
    payload = {
        "inputs": [
            {
                "name": "INPUT0",
                "shape": [1, len(vector)],
                "datatype": "FP32",
                "data": vector,
            }
        ],
        "outputs": [{"name": "OUTPUT0"}],
    }
    req = urllib.request.Request(
        f"{SERVER_URL}/v2/models/{model_name}/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["outputs"][0]["data"]


def expected(vector: list[float]) -> list[float]:
    return [float((2 * x + 3) ** 2) for x in vector]


def direct_demo(vector: list[float]) -> None:
    mul2 = infer("mul2", vector)
    add3 = infer("add3", mul2)
    square = infer("square", add3)
    ensemble = infer("f_x_ensemble", vector)
    print("=== Direct Step Demo ===")
    print(f"x         = {vector}")
    print(f"2x        = {mul2}")
    print(f"2x + 3    = {add3}")
    print(f"(2x + 3)^2= {square}")
    print(f"ensemble  = {ensemble}")
    print()


def async_demo(vectors: list[list[float]]) -> None:
    barrier = threading.Barrier(len(vectors))

    def worker(vector: list[float]) -> tuple[list[float], list[float], list[float]]:
        barrier.wait()
        result = infer("f_x_ensemble", vector)
        return vector, result, expected(vector)

    print("=== Async Ensemble Demo ===")
    with ThreadPoolExecutor(max_workers=len(vectors)) as pool:
        futures = [pool.submit(worker, vector) for vector in vectors]
        for future in futures:
            vector, result, target = future.result()
            print(f"x={vector} -> result={result} expected={target}")
    print()
    print("If dynamic batching worked, docker logs should show request_count > 1")


def main() -> None:
    direct_demo([1.0, 2.0, 3.0, 4.0])
    async_demo(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [0.0, -1.0, 1.0, 2.0],
            [10.0, 20.0, 30.0, 40.0],
        ]
    )


if __name__ == "__main__":
    main()
