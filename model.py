import math

import torch
import torch.nn as nn
import torch.nn.functional as F


PGLD_MODES = ("prototype", "mmrp", "clar", "none")


class ConvNormActivation(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SingleBottleneck(nn.Module):
    """Fuse the three distillation-level teacher features into one compact latent."""

    def __init__(self, teacher_channels=(256, 512, 1024), projection_channels=(64, 128, 256)):
        super().__init__()
        self.projections = nn.ModuleList(
            ConvNormActivation(in_channels, out_channels)
            for in_channels, out_channels in zip(teacher_channels, projection_channels)
        )
        self.fusion = ConvNormActivation(sum(projection_channels), projection_channels[-1])

    def forward(self, teacher_features):
        target_size = teacher_features[2].shape[-2:]
        projected = []
        for projection, feature in zip(self.projections, teacher_features[:3]):
            feature = F.adaptive_avg_pool2d(feature, target_size)
            projected.append(projection(feature))
        return self.fusion(torch.cat(projected, dim=1))


class NormalPrototypeMemory(nn.Module):
    """EMA normal prototypes in the deterministic SNB mean-feature space."""

    def __init__(self, num_prototypes, channels, momentum):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_prototypes, channels))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def _initialize(self, normalized_tokens):
        indices = torch.linspace(
            0,
            normalized_tokens.shape[0] - 1,
            steps=self.num_prototypes,
            device=normalized_tokens.device,
        ).round().long()
        self.prototypes.copy_(normalized_tokens.detach()[indices])
        self.initialized.fill_(True)

    def forward(self, mu):
        channels = mu.shape[1]
        raw_tokens = mu.permute(0, 2, 3, 1).reshape(-1, channels)
        normalized_tokens = F.normalize(raw_tokens, dim=1)
        if not bool(self.initialized):
            self._initialize(normalized_tokens)
        similarity = normalized_tokens @ self.prototypes.t()
        assignment = similarity.argmax(dim=1)
        nearest_prototypes = self.prototypes[assignment].detach()
        return (
            raw_tokens,
            normalized_tokens,
            assignment,
            nearest_prototypes,
        )

    @torch.no_grad()
    def update(self, normalized_tokens, assignment):
        detached_tokens = normalized_tokens.detach()
        for prototype_index in range(self.num_prototypes):
            assigned_tokens = detached_tokens[assignment == prototype_index]
            if assigned_tokens.shape[0] > 0:
                batch_mean = assigned_tokens.mean(dim=0)
                updated = (
                    self.momentum * self.prototypes[prototype_index]
                    + (1.0 - self.momentum) * batch_mean
                )
                self.prototypes[prototype_index].copy_(F.normalize(updated, dim=0))


class StochasticNormalityBottleneckStudent(nn.Module):
    """NRRD student with SNB and configurable PGLD training branch."""

    def __init__(
        self,
        decoder,
        num_prototypes,
        prototype_momentum,
        latent_mask_min_ratio,
        latent_mask_max_ratio,
        prototype_extrapolation_min,
        prototype_extrapolation_max,
        pgld_mode: str = "prototype",
    ):
        super().__init__()
        if pgld_mode not in PGLD_MODES:
            raise ValueError(
                f"Unsupported pgld_mode: {pgld_mode!r}; expected one of {PGLD_MODES}"
            )
        self.bottleneck = SingleBottleneck()
        self.mu_head = nn.Conv2d(256, 256, kernel_size=1)
        self.logvar_head = nn.Conv2d(256, 256, kernel_size=1)
        self.prototype_memory = NormalPrototypeMemory(
            num_prototypes=num_prototypes,
            channels=256,
            momentum=prototype_momentum,
        )
        self.latent_mask_min_ratio = latent_mask_min_ratio
        self.latent_mask_max_ratio = latent_mask_max_ratio
        self.prototype_extrapolation_min = prototype_extrapolation_min
        self.prototype_extrapolation_max = prototype_extrapolation_max
        self.pgld_mode = pgld_mode
        self.direction_generator = None
        self.input_alignment = nn.Conv2d(256, 2048, kernel_size=1, bias=False)
        self.decoder = decoder

    def decode_latent(self, latent):
        decoder_size = (latent.shape[-2] // 2, latent.shape[-1] // 2)
        latent = F.adaptive_avg_pool2d(latent, decoder_size)
        return self.decoder(self.input_alignment(latent))

    def _spatial_latent_mask(self, latent):
        batch_size, _, height, width = latent.shape
        spatial_area = height * width
        min_area = max(1, math.ceil(self.latent_mask_min_ratio * spatial_area))
        max_area = max(min_area, math.floor(self.latent_mask_max_ratio * spatial_area))
        valid_shapes = [
            (rectangle_height, rectangle_width)
            for rectangle_height in range(1, height + 1)
            for rectangle_width in range(1, width + 1)
            if min_area <= rectangle_height * rectangle_width <= max_area
        ]
        mask = latent.new_zeros((batch_size, 1, height, width))
        for batch_index in range(batch_size):
            target_area = float(
                torch.empty((), device=latent.device).uniform_(min_area, max_area + 1)
            )
            target_aspect = float(
                torch.empty((), device=latent.device).uniform_(0.5, 2.0)
            )
            rectangle_height, rectangle_width = min(
                valid_shapes,
                key=lambda shape: (
                    abs(shape[0] * shape[1] - target_area),
                    abs(shape[0] / shape[1] - target_aspect),
                ),
            )
            top = int(
                torch.randint(0, height - rectangle_height + 1, (), device=latent.device)
            )
            left = int(
                torch.randint(0, width - rectangle_width + 1, (), device=latent.device)
            )
            mask[
                batch_index,
                :,
                top : top + rectangle_height,
                left : left + rectangle_width,
            ] = 1.0
        return mask

    def forward(self, teacher_features):
        fused_feature = self.bottleneck(teacher_features)
        mu = self.mu_head(fused_feature)
        logvar = self.logvar_head(fused_feature)
        if not self.training:
            return self.decode_latent(mu), mu, logvar

        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        clean_student_features = self.decode_latent(latent)
        if self.pgld_mode == "none":
            return (
                clean_student_features,
                None,
                mu,
                logvar,
                latent,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        (
            raw_tokens,
            normalized_tokens,
            assignment,
            nearest_prototypes,
        ) = self.prototype_memory(mu)

        if self.pgld_mode == "clar":
            # Identity auxiliary input; keep the original rho and mask RNG draws.
            rho = torch.empty(
                (mu.shape[0], 1, 1, 1), device=mu.device, dtype=mu.dtype
            ).uniform_(self.prototype_extrapolation_min, self.prototype_extrapolation_max)
            rho = torch.ones_like(rho)
            extrapolated_mu = latent
            mask = self._spatial_latent_mask(latent)
            pseudo_latent = latent
        else:
            token_magnitude = raw_tokens.norm(dim=1, keepdim=True)
            prototype_anchors = token_magnitude * nearest_prototypes
            batch_size, channels, height, width = mu.shape
            anchor_map = prototype_anchors.reshape(
                batch_size, height, width, channels
            ).permute(0, 3, 1, 2)
            rho = torch.empty(
                (batch_size, 1, 1, 1), device=mu.device, dtype=mu.dtype
            ).uniform_(self.prototype_extrapolation_min, self.prototype_extrapolation_max)
            if self.pgld_mode == "prototype":
                extrapolated_mu = anchor_map + rho * (mu - anchor_map)
            else:  # self.pgld_mode == "mmrp"
                delta_proto = (rho - 1.0) * (mu - anchor_map)
                magnitude = torch.linalg.vector_norm(
                    delta_proto.float(), dim=1, keepdim=True
                )
                if (
                    self.direction_generator is None
                    or self.direction_generator.device != mu.device
                ):
                    self.direction_generator = torch.Generator(device=mu.device)
                    self.direction_generator.manual_seed(
                        torch.initial_seed() ^ 0x4D4D5250
                    )
                noise = torch.randn(
                    mu.shape,
                    generator=self.direction_generator,
                    device=mu.device,
                    dtype=torch.float32,
                )
                direction = F.normalize(noise, dim=1, eps=1e-8)
                extrapolated_mu = mu + (magnitude * direction).to(mu.dtype)
            mask = self._spatial_latent_mask(latent)
            pseudo_latent = (1.0 - mask) * latent + mask * extrapolated_mu
        denoising_student_features = self.decode_latent(pseudo_latent)
        return (
            clean_student_features,
            denoising_student_features,
            mu,
            logvar,
            latent,
            mask,
            extrapolated_mu,
            pseudo_latent,
            normalized_tokens,
            assignment,
            rho,
        )

