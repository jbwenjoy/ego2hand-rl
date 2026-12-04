"""Batched quaternion helpers in scalar-first convention."""

import torch


def multiply(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    w, v = first[..., :1], first[..., 1:]
    x, y = second[..., :1], second[..., 1:]
    return torch.cat((w * x - (v * y).sum(dim=-1, keepdim=True), w * y + x * v + torch.cross(v, y, dim=-1)), dim=-1)


def canonical(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)


def conjugate(quaternion: torch.Tensor) -> torch.Tensor:
    return torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)


def rotate(quaternion: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    pure = torch.cat((torch.zeros_like(vector[..., :1]), vector), dim=-1)
    return multiply(multiply(quaternion, pure), conjugate(quaternion))[..., 1:]
