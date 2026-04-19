#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2.4.4",
#     "tritony>=0.0.20",
# ]
#
# [[tool.uv.index]]
# url = "https://pypi.org/simple"
#
# [[tool.uv.index]]
# url = "https://pypi.rtzr.ai/simple"
# ///
"""Minimal tritony client for the ensemble examples in this repository."""

from __future__ import annotations

import argparse

import numpy as np

from tritony import InferenceClient


DEFAULT_VECTORS = np.asarray(
    [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [0.0, -1.0, 1.0, 2.0],
        [10.0, 20.0, 30.0, 40.0],
    ],
    dtype=np.float32,
)


def expected(vectors: np.ndarray) -> np.ndarray:
    return (2.0 * vectors + 3.0) ** 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        default="f_x_ensemble",
        help="Use f_x_ensemble for python backend or f_x_ensemble_pt for torch backend.",
    )
    parser.add_argument(
        "--server-url",
        default="localhost:8001",
        help="tritony client target. Use host:grpc_port form.",
    )
    parser.add_argument(
        "--protocol",
        default="grpc",
        choices=("grpc", "http"),
        help="tritony protocol. gRPC on :8001 is the simplest path here.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Disable tritony async request fan-out and use sync requests instead.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    client = InferenceClient.create_with(
        args.model_name,
        args.server_url,
        input_dims=1,
        protocol=args.protocol,
        run_async=not args.sync,
    )

    result = np.asarray(client(DEFAULT_VECTORS), dtype=np.float32)
    target = expected(DEFAULT_VECTORS)

    print(f"model={args.model_name}")
    print(f"protocol={args.protocol}")
    print()

    for vector, output, target_row in zip(DEFAULT_VECTORS, result, target, strict=True):
        print(
            "x="
            f"{vector.tolist()} -> "
            f"result={output.tolist()} "
            f"expected={target_row.tolist()}"
        )

    if not np.allclose(result, target):
        raise SystemExit("result mismatch")

    print()
    print("all outputs matched expected f(x) = (2x + 3)^2")


if __name__ == "__main__":
    main()
