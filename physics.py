"""Finite-difference continuity and momentum losses used by PRF-CNN."""
import torch
import torch.nn.functional as F
from dataclasses import dataclass

MIN_SCALE = 1e-12


@dataclass(frozen=True)
class FlowFieldScales:
    """Characteristic scales for the dimensionless steady flow fields."""

    length: float
    velocity: float
    pressure: float
    pressure_reference: float
    pressure_gradient_factor: float


def masked_average(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.shape[1] == 1 and values.shape[1] != 1:
        mask = mask.expand_as(values)
    denominator = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denominator


def masked_mse(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_average(values.square(), mask)


def transform_residual_loss(
    raw_residual_loss: torch.Tensor,
    residual_loss_scale: float | None,
    residual_loss_transform: str,
    scale_argument: str,
) -> torch.Tensor:
    """Keep raw residuals interpretable while scaling by the numerical floor."""
    if residual_loss_transform == "raw":
        return raw_residual_loss
    if residual_loss_transform != "log_relative":
        raise ValueError(f"Unsupported residual loss transform: {residual_loss_transform}")
    if residual_loss_scale is None or residual_loss_scale <= MIN_SCALE:
        raise ValueError(
            f"{scale_argument} must be positive when using "
            "a log_relative residual loss transform."
        )
    scale = raw_residual_loss.new_tensor(float(residual_loss_scale))
    return torch.log1p(raw_residual_loss / scale)


def transform_momentum_loss(
    raw_momentum_loss: torch.Tensor,
    momentum_loss_scale: float | None,
    momentum_loss_transform: str,
) -> torch.Tensor:
    return transform_residual_loss(
        raw_momentum_loss,
        momentum_loss_scale,
        momentum_loss_transform,
        "--momentum-loss-scale",
    )


def conv3x3(field: torch.Tensor, kernel: list[list[float]], scale: float) -> torch.Tensor:
    weight = field.new_tensor(kernel).view(1, 1, 3, 3) * scale
    return F.conv2d(field, weight, padding=1)


def sobel_gradients(
    field: torch.Tensor,
    dx: float,
    dy: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_x = conv3x3(
        field,
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        1.0 / (8.0 * dx),
    )
    grad_y = conv3x3(
        field,
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        1.0 / (8.0 * dy),
    )
    return grad_x, grad_y


def laplacian(field: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    second_x = conv3x3(
        field,
        [[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]],
        1.0 / (dx * dx),
    )
    second_y = conv3x3(
        field,
        [[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]],
        1.0 / (dy * dy),
    )
    return second_x + second_y


def eroded_fluid_mask(mask: torch.Tensor) -> torch.Tensor:
    eroded = (F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1) > 0.999).to(mask.dtype)
    eroded = eroded.clone()
    eroded[..., 0, :] = 0.0
    eroded[..., -1, :] = 0.0
    eroded[..., :, 0] = 0.0
    eroded[..., :, -1] = 0.0
    return eroded


def steady_residual_losses(
    prediction: torch.Tensor,
    valid_mask: torch.Tensor,
    scales: FlowFieldScales,
    reynolds_number: float,
    include_convection: bool,
    continuity_loss_scale: float | None = None,
    continuity_loss_transform: str = "raw",
    momentum_loss_scale: float | None = None,
    momentum_loss_transform: str = "raw",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pressure = prediction[:, 0:1]
    velocity_x = prediction[:, 1:2]
    velocity_y = prediction[:, 2:3]
    height, width = prediction.shape[-2:]
    dx = 1.0 / max(width - 1, 1)
    dy = 1.0 / max(height - 1, 1)
    reynolds = max(float(reynolds_number), 1e-8)

    dp_dx, dp_dy = sobel_gradients(pressure, dx, dy)
    du_dx, du_dy = sobel_gradients(velocity_x, dx, dy)
    dv_dx, dv_dy = sobel_gradients(velocity_y, dx, dy)
    laplace_u = laplacian(velocity_x, dx, dy)
    laplace_v = laplacian(velocity_y, dx, dy)

    continuity = du_dx + dv_dy
    if include_convection:
        advective_u = velocity_x * du_dx + velocity_y * du_dy
        advective_v = velocity_x * dv_dx + velocity_y * dv_dy
    else:
        advective_u = torch.zeros_like(velocity_x)
        advective_v = torch.zeros_like(velocity_y)

    stokes_x = scales.pressure_gradient_factor * dp_dx - laplace_u
    stokes_y = scales.pressure_gradient_factor * dp_dy - laplace_v
    if include_convection:
        momentum_x = advective_u + stokes_x / reynolds
        momentum_y = advective_v + stokes_y / reynolds
    else:
        momentum_x = stokes_x
        momentum_y = stokes_y
    residual_mask = eroded_fluid_mask(valid_mask)
    raw_continuity_loss = masked_mse(continuity, residual_mask)
    raw_momentum_loss = 0.5 * (
        masked_mse(momentum_x, residual_mask)
        + masked_mse(momentum_y, residual_mask)
    )
    continuity_loss = transform_residual_loss(
        raw_continuity_loss,
        continuity_loss_scale,
        continuity_loss_transform,
        "--continuity-loss-scale",
    )
    momentum_loss = transform_momentum_loss(
        raw_momentum_loss,
        momentum_loss_scale,
        momentum_loss_transform,
    )
    return raw_continuity_loss, raw_momentum_loss, continuity_loss, momentum_loss
