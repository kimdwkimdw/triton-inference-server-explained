#!/usr/bin/env python3
"""Export TorchScript models for the Triton torch example."""

from __future__ import annotations

from pathlib import Path

import torch


BASE_DIR = Path(__file__).resolve().parent
MODEL_REPO = BASE_DIR / "model_repository"


class Mul2(torch.nn.Module):
    def forward(self, input__0: torch.Tensor) -> torch.Tensor:
        return input__0 * 2.0


class Add3(torch.nn.Module):
    def forward(self, input__0: torch.Tensor) -> torch.Tensor:
        return input__0 + 3.0


class Square(torch.nn.Module):
    def forward(self, input__0: torch.Tensor) -> torch.Tensor:
        return input__0 ** 2.0


def export(module: torch.nn.Module, output_path: Path) -> None:
    scripted = torch.jit.script(module.eval())
    scripted.save(str(output_path))


def main() -> None:
    export(Mul2(), MODEL_REPO / "mul2_pt" / "1" / "model.pt")
    export(Add3(), MODEL_REPO / "add3_pt" / "1" / "model.pt")
    export(Square(), MODEL_REPO / "square_pt" / "1" / "model.pt")
    print("exported TorchScript models")


if __name__ == "__main__":
    main()
