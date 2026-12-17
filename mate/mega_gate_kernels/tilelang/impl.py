"""MP31 MegaGate implementation and execution lifecycle."""

from __future__ import annotations

from typing import Any

import torch

from mate._backend import resolve_backend
from mate.execution_context import (
    is_fake_mode,
    raise_complete_if_dry_run,
    skip_kernel_launch_if_dry_run,
)

from .._input import _MegaGateInput
from ..validation import (
    check_inputs,
    prepare_inputs,
    validate_fixed_routing_indices,
)
from .common import (
    MAX_CHUNK_ROWS,
    MegaGateSchedule,
    expert_capacity,
    route_arguments,
    route_kernel,
    routing_flags,
)
from .mp31 import MP31_BACKEND

Arch = tuple[int, int]
MP31_ARCH: Arch = (3, 1)


class MegaGateTilelangImpl:
    """Unified two-kernel (projection + route) implementation for MP31."""

    def __init__(self, target: Arch = MP31_ARCH) -> None:
        self.target = target
        arch_backend = {
            MP31_ARCH: MP31_BACKEND,
        }.get(target)
        if arch_backend is None:
            raise ValueError(f"MegaGate requires MP31, got {target}")
        self._arch_backend = arch_backend
        self._proj_modules: dict[tuple[torch.device, tuple[object, ...]], Any] = {}
        self._route_modules: dict[
            tuple[
                torch.device,
                int,
                int,
                int,
                int,
                bool,
                bool,
                int,
                int,
            ],
            Any,
        ] = {}

    def sanitize(self, inputs: _MegaGateInput) -> None:
        resolve_backend(
            inputs.backend,
            supported=("tilelang",),
            allow_auto=True,
            default="auto",
        )
        reason = check_inputs(inputs)
        if reason is not None:
            raise ValueError(reason)
        prepare_inputs(inputs)

    def __call__(self, inputs: _MegaGateInput):
        self.sanitize(inputs)
        if inputs.x.shape[0] == 0:
            raise_complete_if_dry_run()
            return inputs.out
        launch = not skip_kernel_launch_if_dry_run() and not is_fake_mode()
        with torch.musa.device(inputs.x.device):
            if launch:
                validate_fixed_routing_indices(inputs)
            self._execute(inputs, launch=launch)
            raise_complete_if_dry_run()
        return inputs.out

    def _compile_or_get(
        self,
        device: torch.device,
        experts: int,
        capacity: int,
        topk: int,
        shared: int,
        flags: int,
        hidden: int,
        schedule: MegaGateSchedule,
        vectorized: bool,
        projection_args: tuple[Any, ...],
        route_args: tuple[Any, ...],
    ) -> tuple[Any, Any]:
        proj_cfg = self._arch_backend.projection_key(experts, schedule, hidden)
        proj_key = (device, proj_cfg)
        proj_mod = self._proj_modules.get(proj_key)
        if proj_mod is None:
            proj_mod = self._arch_backend.build_projection(proj_cfg).compile(
                *projection_args
            )
            self._proj_modules[proj_key] = proj_mod

        route_key = (
            device,
            capacity,
            topk,
            shared,
            flags,
            vectorized,
            schedule.small_top6,
            schedule.block_rows,
            schedule.split_k,
        )
        route_mod = self._route_modules.get(route_key)
        if route_mod is None:
            route_mod = route_kernel(
                self._arch_backend.arch_name,
                self._arch_backend.route_options,
                capacity,
                topk,
                shared=shared,
                flags=flags,
                vectorized=vectorized,
                small_top6=schedule.small_top6,
                block_rows=schedule.block_rows,
                split_k=schedule.split_k,
            ).compile(*route_args)
            self._route_modules[route_key] = route_mod
        return proj_mod, route_mod

    def _execute(self, inputs: _MegaGateInput, *, launch: bool):
        device = inputs.x.device
        total_rows, hidden = inputs.x.shape
        experts, topk = inputs.weight.shape[0], inputs.num_topk
        capacity = expert_capacity(experts)
        shared = inputs.num_shared_experts if inputs.use_shared_as_routed else 0
        flags = routing_flags(inputs)
        vectorized = inputs.aligned_biases

        chunk_size = min(total_rows, MAX_CHUNK_ROWS)
        first_schedule = self._arch_backend.schedule(
            chunk_size,
            experts,
            topk,
            hidden,
            vectorized=vectorized,
        )
        logits_buf = torch.empty(
            (first_schedule.split_k, chunk_size, experts),
            device=device,
            dtype=torch.float32,
        )

        compiled: list[Any] = []
        seen_schedules: set[MegaGateSchedule] = set()
        for row_start in range(0, total_rows, MAX_CHUNK_ROWS):
            row_end = min(row_start + MAX_CHUNK_ROWS, total_rows)
            chunk_rows = row_end - row_start
            if chunk_rows == chunk_size:
                schedule = first_schedule
                logits = logits_buf
            else:
                schedule = self._arch_backend.schedule(
                    chunk_rows,
                    experts,
                    topk,
                    hidden,
                    vectorized=vectorized,
                )
                logits = torch.empty(
                    (schedule.split_k, chunk_rows, experts),
                    device=device,
                    dtype=torch.float32,
                )
            if not launch and schedule in seen_schedules:
                continue
            x_chunk = (
                inputs.x
                if row_start == 0 and row_end == total_rows
                else inputs.x[row_start:row_end]
            )
            projection_args = (x_chunk, inputs.weight, logits)
            route_args = (
                logits,
                *route_arguments(inputs, row_start=row_start, row_end=row_end),
            )
            modules = self._compile_or_get(
                device,
                experts,
                capacity,
                topk,
                shared,
                flags,
                hidden,
                schedule,
                vectorized,
                projection_args,
                route_args,
            )
            if launch:
                modules[0](*projection_args)
                modules[1](*route_args)
            else:
                seen_schedules.add(schedule)
                compiled.extend(modules)
        return tuple(compiled)
