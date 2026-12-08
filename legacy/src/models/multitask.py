from __future__ import annotations

import torch
from torch import nn

from .layers import MLP

TASK_NAMES = ("clicks", "carts", "orders")


class SharedBottom(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.bottom = MLP(input_dim, [hidden_dim, hidden_dim], dropout=dropout)
        self.towers = nn.ModuleDict({t: MLP(hidden_dim, [hidden_dim // 2], 1, dropout) for t in TASK_NAMES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.bottom(x)
        return {t: tower(shared).squeeze(-1) for t, tower in self.towers.items()}


class MMoE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        expert_dim: int = 64,
        num_experts: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleList([MLP(input_dim, [expert_dim], dropout=dropout) for _ in range(num_experts)])
        self.gates = nn.ModuleDict({t: nn.Linear(input_dim, num_experts) for t in TASK_NAMES})
        self.towers = nn.ModuleDict({t: MLP(expert_dim, [expert_dim // 2], 1, dropout) for t in TASK_NAMES})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        expert_out = torch.stack([e(x) for e in self.experts], dim=1)
        outputs: dict[str, torch.Tensor] = {}
        for task in TASK_NAMES:
            gate = torch.softmax(self.gates[task](x), dim=-1)
            mixed = torch.sum(expert_out * gate.unsqueeze(-1), dim=1)
            outputs[task] = self.towers[task](mixed).squeeze(-1)
        return outputs


class CGCLayer(nn.Module):
    """One Customized Gate Control layer used by PLE."""

    def __init__(
        self,
        input_dim: int,
        expert_dim: int,
        num_shared_experts: int,
        num_task_experts: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.shared_experts = nn.ModuleList(
            [MLP(input_dim, [expert_dim], dropout=dropout) for _ in range(num_shared_experts)]
        )
        self.task_experts = nn.ModuleDict(
            {
                task: nn.ModuleList(
                    [MLP(input_dim, [expert_dim], dropout=dropout) for _ in range(num_task_experts)]
                )
                for task in TASK_NAMES
            }
        )
        task_gate_size = num_task_experts + num_shared_experts
        shared_gate_size = num_shared_experts + len(TASK_NAMES) * num_task_experts
        self.task_gates = nn.ModuleDict(
            {task: nn.Linear(input_dim, task_gate_size) for task in TASK_NAMES}
        )
        self.shared_gate = nn.Linear(input_dim, shared_gate_size)

    def forward(
        self,
        task_inputs: dict[str, torch.Tensor],
        shared_input: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        shared_outputs = [expert(shared_input) for expert in self.shared_experts]
        task_expert_outputs = {
            task: [expert(task_inputs[task]) for expert in self.task_experts[task]]
            for task in TASK_NAMES
        }

        task_outputs: dict[str, torch.Tensor] = {}
        for task in TASK_NAMES:
            experts = torch.stack(task_expert_outputs[task] + shared_outputs, dim=1)
            gate = torch.softmax(self.task_gates[task](task_inputs[task]), dim=-1)
            task_outputs[task] = torch.sum(experts * gate.unsqueeze(-1), dim=1)

        all_experts: list[torch.Tensor] = []
        for task in TASK_NAMES:
            all_experts.extend(task_expert_outputs[task])
        all_experts.extend(shared_outputs)
        shared_stack = torch.stack(all_experts, dim=1)
        shared_gate = torch.softmax(self.shared_gate(shared_input), dim=-1)
        new_shared = torch.sum(shared_stack * shared_gate.unsqueeze(-1), dim=1)
        return task_outputs, new_shared


class PLE(nn.Module):
    """Progressive Layered Extraction with stacked CGC layers."""

    def __init__(
        self,
        input_dim: int,
        expert_dim: int = 64,
        num_shared_experts: int = 2,
        num_task_experts: int = 1,
        dropout: float = 0.1,
        num_levels: int = 2,
    ) -> None:
        super().__init__()
        if num_levels < 1:
            raise ValueError("num_levels must be >= 1")
        layers: list[CGCLayer] = []
        current_dim = input_dim
        for _ in range(num_levels):
            layers.append(
                CGCLayer(
                    current_dim,
                    expert_dim,
                    num_shared_experts,
                    num_task_experts,
                    dropout,
                )
            )
            current_dim = expert_dim
        self.layers = nn.ModuleList(layers)
        self.towers = nn.ModuleDict(
            {task: MLP(expert_dim, [expert_dim // 2], 1, dropout) for task in TASK_NAMES}
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        task_inputs = {task: x for task in TASK_NAMES}
        shared_input = x
        for layer in self.layers:
            task_inputs, shared_input = layer(task_inputs, shared_input)
        return {
            task: self.towers[task](task_inputs[task]).squeeze(-1)
            for task in TASK_NAMES
        }
