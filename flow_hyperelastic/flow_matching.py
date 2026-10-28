"""
Rectified Flow Matching for hyperelastic constitutive model generation.

Replaces the DDPM scheduler entirely. No noise schedule, no beta, no alpha_bar.
Straight-line interpolation from noise to data, ODE integration for sampling.

References:
  Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023
  Liu et al., "Flow Straight and Fast: Rectified Flow", ICLR 2023
"""

import torch
import torch.nn.functional as F
import numpy as np


def _check_deconv_lambda(deconv_lambda):
    """ValueError unless ``deconv_lambda`` is a finite number >= 0."""
    lam = float(deconv_lambda)
    if not (np.isfinite(lam) and lam >= 0.0):
        raise ValueError(f"deconv_lambda must be finite and >= 0, got {deconv_lambda!r}")
    return lam


def smoothness_deconvolution(v, domain_mask, deconv_lambda):
    """Undo the ``--lambda_smooth`` shrinkage of a predicted velocity: (I + λG) v.

    Training minimises, for a batch of B samples sharing one mask with N
    admissible pixels (``loss_mse`` + ``lambda_smooth`` term of the training
    loops; train_flow_remote.py:549-557 and train_flow.py:820-829 at 2881e0f),

        L(v) = Σ_b ||v_b − u_b||²_M / (B N)
             + λ [ Σ_b ||D_h v_b||² / (B E_h) + Σ_b ||D_v v_b||² / (B E_v) ]

    where the second bracket is ``compute_smoothness_loss`` (train_flow.py:290-307):
    D_h / D_v are forward differences over horizontally / vertically adjacent
    pixel pairs that are BOTH admissible and E_h / E_v are the numbers of such
    pairs. L is quadratic in v and the penalty does not involve the target u,
    so the loss-optimal network output at every x_t is

        v* = (I + λG)⁻¹ E[u | x_t],   G = N (D_hᵀD_h / E_h + D_vᵀD_v / E_v),

    i.e. the conditional-mean velocity shrunk by ≈ 1/(1 + λ|D(k)|²) per
    Fourier mode. G is the masked graph Laplacian of the admissible pixels
    (boundary pixels simply have fewer neighbours), normalised relative to the
    MSE, so applying (I + λG) — one explicit stencil, no solve — recovers
    E[u | x_t] exactly on every admissible pixel, boundary ring included.
    N, E_h and E_v are counted per sample from ``domain_mask`` (identical to the
    batch-level counts when every sample shares the mask, as in training); the
    1e-8 guards of the training denominators are ignored (relative effect
    < 1e-11). Only the quadratic smoothness penalty is inverted: other velocity
    penalties (``--lambda_stress``, path-convexity hinges, ...) are not.

    Args:
        v: (B, 1, H, W) velocity.
        domain_mask: (B or 1, 1, H, W) 0/1 admissibility mask, or None (all ones).
        deconv_lambda: λ (the checkpoint's ``lambda_smooth``; 0.1 by default in
            training). 0 returns ``v`` unchanged (same object). Must be finite
            and >= 0: a negative λ would smooth instead of deconvolve
            (ValueError).

    Returns:
        (I + λG) v, zero outside the mask.
    """
    _check_deconv_lambda(deconv_lambda)
    if not deconv_lambda:
        return v
    m = torch.ones_like(v) if domain_mask is None else domain_mask.to(v.dtype).expand_as(v)
    v = v * m
    mh = m[..., :, 1:] * m[..., :, :-1]
    mv = m[..., 1:, :] * m[..., :-1, :]
    dh = (v[..., :, 1:] - v[..., :, :-1]) * mh
    dv = (v[..., 1:, :] - v[..., :-1, :]) * mv
    # Dᵀd: an edge difference goes negatively to its first and positively to
    # its second pixel.
    Lh = F.pad(-dh, (0, 1)) + F.pad(dh, (1, 0))
    Lv = F.pad(-dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
    dims = tuple(range(1, v.dim()))
    n = m.sum(dim=dims, keepdim=True)
    eh = mh.sum(dim=dims, keepdim=True)
    ev = mv.sum(dim=dims, keepdim=True)
    Gv = n * (Lh / eh.clamp(min=1.0) + Lv / ev.clamp(min=1.0))
    return (v + float(deconv_lambda) * Gv) * m


class FlowMatchingScheduler:
    """
    Manages flow matching interpolation and ODE sampling.

    Training: construct x_t on straight-line path, compute target velocity.
    Sampling: integrate ODE from t=0 (noise) to t=1 (data).
    """

    def __init__(self, device='cpu'):
        self.device = device

    # ----------------------------------------------------------------
    # Training utilities
    # ----------------------------------------------------------------

    def sample_t(self, batch_size, distribution='uniform',
                 logit_normal_mean=0.0, logit_normal_std=1.0,
                 uniform_mix=0.0):
        """Sample time from (0, 1).

        Avoids exact 0 and 1 to prevent degenerate interpolants.

        Args:
            batch_size: number of samples
            distribution: 'uniform' or 'logit_normal'
            logit_normal_mean: mean of the normal in logit space
            logit_normal_std: std of the normal in logit space
            uniform_mix: probability of replacing each draw by a U(0, 1) draw.
                The logit-normal(0, 1) puts ~5e-5 of its mass above t = 0.98, where
                the sampler's last steps (and an endpoint readout) evaluate
                the network; a uniform component of weight p puts ≈ 0.02 p
                there. 0.0 (default and legacy) consumes exactly the legacy
                random draws, so it is bitwise the old sampler.
        """
        if distribution == 'logit_normal':
            u = torch.randn(batch_size, device=self.device) * logit_normal_std + logit_normal_mean
            t = torch.sigmoid(u)
        else:
            t = torch.rand(batch_size, device=self.device)
        if not 0.0 <= uniform_mix <= 1.0:
            raise ValueError("uniform_mix must lie in [0, 1]")
        if uniform_mix > 0:
            t_uni = torch.rand(batch_size, device=self.device)
            pick = torch.rand(batch_size, device=self.device) < uniform_mix
            t = torch.where(pick, t_uni, t)
        return t.clamp(1e-5, 1.0 - 1e-5)

    def interpolate(self, x_0, x_1, t):
        """
        Compute interpolant x_t = (1-t)*x_0 + t*x_1 and target velocity.

        Args:
            x_0: (B, 1, 64, 64) noise samples ~ N(0, I)
            x_1: (B, 1, 64, 64) data samples
            t:   (B,) time values in [0, 1]

        Returns:
            x_t:      (B, 1, 64, 64) interpolated samples
            velocity: (B, 1, 64, 64) target = x_1 - x_0
        """
        t_exp = t[:, None, None, None]  # (B, 1, 1, 1)
        x_t = (1.0 - t_exp) * x_0 + t_exp * x_1
        velocity = x_1 - x_0
        return x_t, velocity

    # ----------------------------------------------------------------
    # ODE solvers
    # ----------------------------------------------------------------

    def _eval_velocity(self, model, x, t_scalar, cond_channels, B,
                       class_id=None):
        """Evaluate the velocity network at a single time value.

        ``class_id`` is forwarded to models that support the Stage-4
        class-conditioning path. Unconditional models ignore it.
        """
        t = torch.full((B,), t_scalar, device=self.device)
        model_input = torch.cat([x, cond_channels], dim=1)
        if class_id is None:
            return model(model_input, t)
        return model(model_input, t, class_id=class_id)

    def _projection_alpha(
        self,
        t_next,
        schedule="quadratic",
        power=2.0,
        alpha_min=0.0,
        alpha_max=1.0,
    ):
        """Compute relaxed projection blend factor for the next time step."""
        if schedule == "linear":
            alpha_raw = t_next
        elif schedule == "quadratic":
            alpha_raw = t_next ** power
        else:
            raise ValueError(f"Unknown projection alpha schedule: {schedule}")

        alpha = alpha_min + (alpha_max - alpha_min) * alpha_raw
        return float(np.clip(alpha, min(alpha_min, alpha_max), max(alpha_min, alpha_max)))

    # ----------------------------------------------------------------
    # Observation projection (shared by conditioned and CFG samplers)
    # ----------------------------------------------------------------

    def _apply_observation_projection(
        self, x, t_next, x0_obs, obs_values_2d, obs_mask_2d, domain_mask,
        projection_mode, projection_alpha_schedule, projection_alpha_power,
        projection_alpha_min, projection_alpha_max,
    ):
        """
        Apply observation projection at time t_next.

        Blends x towards the straight-line target at observed locations:
            target = (1-t_next)*x0_obs + t_next*obs_values

        Args:
            x: current state after ODE step
            t_next: next time value in [0, 1]
            x0_obs: cached initial noise at observed locations
            obs_values_2d, obs_mask_2d: observation data and mask
            domain_mask: admissibility mask
            projection_mode: 'hard' or 'relaxed'
            projection_alpha_*: relaxed projection schedule parameters

        Returns:
            x: projected state, zeroed outside domain
        """
        target_val = (1.0 - t_next) * x0_obs + t_next * obs_values_2d
        if projection_mode == 'hard':
            x = obs_mask_2d * target_val + (1.0 - obs_mask_2d) * x
        elif projection_mode == 'relaxed':
            alpha = self._projection_alpha(
                t_next,
                schedule=projection_alpha_schedule,
                power=projection_alpha_power,
                alpha_min=projection_alpha_min,
                alpha_max=projection_alpha_max,
            )
            correction = obs_mask_2d * (target_val - x)
            x = x + alpha * correction
        else:
            raise ValueError(f"Unknown projection mode: {projection_mode}")
        return x * domain_mask

    # ----------------------------------------------------------------
    # Convexity projection (option 2 — separable convexity on grid)
    # ----------------------------------------------------------------

    def _apply_convexity_projection(
        self, x, t_next, domain_mask,
        convexity_alpha_schedule='quadratic',
        convexity_alpha_power=2.0,
        convexity_alpha_min=0.0,
        convexity_alpha_max=0.5,
        norm_params=None,
    ):
        """
        Enforce separable convexity: second differences along each axis >= 0.

        With ``norm_params`` (w_mean, w_std, transform_log) the projection is
        applied to the de-normalised physical energy W/μ0 and mapped back;
        without it (legacy) it acts on the normalised log1p field, where
        convexity is a strictly stronger, physically unjustified requirement.

        For a W-like field x on a 64x64 grid:
          D2_i W[i,j] = W[i+1,j] - 2*W[i,j] + W[i-1,j]   (along axis 2)
          D2_j W[i,j] = W[i,j+1] - 2*W[i,j] + W[i,j-1]   (along axis 3)

        A negative D2 means the function is locally concave in that direction.
        Since D2[i,j] = W[i+1] - 2*W[i] + W[i-1], *decreasing* the center
        pixel W[i,j] *increases* D2. So we apply:

          delta[i,j] = 0.5 * ReLU(-D2[i,j])
          W[i,j] <- W[i,j] - alpha * delta[i,j]

        This makes D2 go from D2 (< 0) toward D2 + 2*delta (= 0 when alpha=1).
        The correction is scaled by alpha(t_next) so it's gentle early in the
        ODE and strict near t=1.

        Only applied on the admissible domain (requires all 3 stencil points
        to be admissible).
        """
        if norm_params is not None:
            s = float(norm_params["w_std"]) + 1e-8
            m = float(norm_params["w_mean"])
            use_log = bool(norm_params.get("transform_log", False))
            z = x * s + m
            W = (torch.expm1(torch.clamp(z, max=12.0)) if use_log else z) * domain_mask
            W = self._apply_convexity_projection(
                W, t_next, domain_mask,
                convexity_alpha_schedule=convexity_alpha_schedule,
                convexity_alpha_power=convexity_alpha_power,
                convexity_alpha_min=convexity_alpha_min,
                convexity_alpha_max=convexity_alpha_max,
                norm_params=None,
            )
            z = torch.log1p(torch.clamp(W, min=-0.999)) if use_log else W
            return ((z - m) / s) * domain_mask
        # Second differences along the I1-axis (axis 2, rows)
        d2_i = x[:, :, 2:, :] - 2.0 * x[:, :, 1:-1, :] + x[:, :, :-2, :]
        # All three stencil points must be admissible
        mask_i = (domain_mask[:, :, 2:, :] *
                  domain_mask[:, :, 1:-1, :] *
                  domain_mask[:, :, :-2, :])

        # Second differences along the I2-axis (axis 3, columns)
        d2_j = x[:, :, :, 2:] - 2.0 * x[:, :, :, 1:-1] + x[:, :, :, :-2]
        mask_j = (domain_mask[:, :, :, 2:] *
                  domain_mask[:, :, :, 1:-1] *
                  domain_mask[:, :, :, :-2])

        # Corrections: positive delta on center pixels where D2 is negative.
        v_i = torch.relu(-d2_i) * mask_i * 0.5
        v_j = torch.relu(-d2_j) * mask_j * 0.5

        correction = torch.zeros_like(x)
        correction[:, :, 1:-1, :] = correction[:, :, 1:-1, :] + v_i
        correction[:, :, :, 1:-1] = correction[:, :, :, 1:-1] + v_j

        alpha = self._projection_alpha(
            t_next,
            schedule=convexity_alpha_schedule,
            power=convexity_alpha_power,
            alpha_min=convexity_alpha_min,
            alpha_max=convexity_alpha_max,
        )
        # Subtract: decreasing the center pixel makes the stencil more convex
        x = x - alpha * correction
        return x * domain_mask

    # ----------------------------------------------------------------
    # Unified ODE sampler
    # ----------------------------------------------------------------

    def _eval_guided_velocity(self, model, x, t_val, cond_channels,
                              domain_mask, B,
                              null_cond_channels=None, guidance_scale=None,
                              class_id=None, null_class_id=None,
                              cfg_w_class=None, deconv_lambda=0.0):
        """Evaluate (optionally guided and deconvolved) velocity at a single time ``t_val``."""
        def deconv(v):
            return smoothness_deconvolution(v, domain_mask, deconv_lambda)

        use_ch_cfg = (guidance_scale is not None and null_cond_channels is not None)
        use_cls_cfg = (cfg_w_class is not None and class_id is not None
                       and null_class_id is not None)

        if use_ch_cfg and use_cls_cfg:
            # Combined Channel-CFG and Class-CFG around the fully unconditional base
            null_cid = torch.full_like(class_id, null_class_id)
            v_cond = self._eval_velocity(
                model, x, t_val, cond_channels, B, class_id=class_id) * domain_mask
            v_null_ch = self._eval_velocity(
                model, x, t_val, null_cond_channels, B, class_id=class_id) * domain_mask
            v_null_cls = self._eval_velocity(
                model, x, t_val, cond_channels, B, class_id=null_cid) * domain_mask
            return deconv(
                v_cond
                + (guidance_scale - 1.0) * (v_cond - v_null_ch)
                + (cfg_w_class - 1.0) * (v_cond - v_null_cls)
            )

        if use_ch_cfg:
            t = torch.full((B,), t_val, device=self.device)
            inp_cond = torch.cat([x, cond_channels], dim=1)
            inp_null = torch.cat([x, null_cond_channels], dim=1)
            if class_id is None:
                v_cond = model(inp_cond, t) * domain_mask
                v_uncond = model(inp_null, t) * domain_mask
            else:
                v_cond = model(inp_cond, t, class_id=class_id) * domain_mask
                v_uncond = model(inp_null, t, class_id=class_id) * domain_mask
            return deconv(v_uncond + guidance_scale * (v_cond - v_uncond))

        if use_cls_cfg:
            null_cid = torch.full_like(class_id, null_class_id)
            v_cond = self._eval_velocity(
                model, x, t_val, cond_channels, B, class_id=class_id
            ) * domain_mask
            v_uncond = self._eval_velocity(
                model, x, t_val, cond_channels, B, class_id=null_cid
            ) * domain_mask
            return deconv(v_uncond + cfg_w_class * (v_cond - v_uncond))

        v = self._eval_velocity(
            model, x, t_val, cond_channels, B, class_id=class_id)
        return deconv(v * domain_mask)

    def _compute_velocity(self, model, x, t_val, dt, cond_channels,
                          domain_mask, B, method='euler',
                          null_cond_channels=None, guidance_scale=None,
                          class_id=None, null_class_id=None,
                          cfg_w_class=None, deconv_lambda=0.0):
        """
        Compute velocity for one ODE step.

        Handles all integration modes:
          - Euler (1 stage)
          - Midpoint / RK2 (2 stages, properly supported under all guidance modes)
          - Channel-CFG, Class-CFG, or combined Channel + Class CFG

        ``deconv_lambda`` > 0 applies :func:`smoothness_deconvolution` to
        every network evaluation (both midpoint stages; the guided
        combination under CFG, which equals deconvolving each branch since
        the operator is linear). 0 leaves the legacy arithmetic untouched.

        Returns:
            v: velocity tensor
        """
        if method == 'midpoint':
            t_mid = t_val + 0.5 * dt
            v1 = self._eval_guided_velocity(
                model, x, t_val, cond_channels, domain_mask, B,
                null_cond_channels=null_cond_channels,
                guidance_scale=guidance_scale,
                class_id=class_id, null_class_id=null_class_id,
                cfg_w_class=cfg_w_class, deconv_lambda=deconv_lambda,
            )
            x_mid = x + 0.5 * dt * v1
            return self._eval_guided_velocity(
                model, x_mid, t_mid, cond_channels, domain_mask, B,
                null_cond_channels=null_cond_channels,
                guidance_scale=guidance_scale,
                class_id=class_id, null_class_id=null_class_id,
                cfg_w_class=cfg_w_class, deconv_lambda=deconv_lambda,
            )

        return self._eval_guided_velocity(
            model, x, t_val, cond_channels, domain_mask, B,
            null_cond_channels=null_cond_channels,
            guidance_scale=guidance_scale,
            class_id=class_id, null_class_id=null_class_id,
            cfg_w_class=cfg_w_class, deconv_lambda=deconv_lambda,
        )

    @torch.no_grad()
    def sample(self, model, shape, cond_channels, domain_mask,
               n_steps=10, method='euler', verbose=False,
               # Legacy channel-CFG options (stress-obs null-cond)
               null_cond_channels=None, guidance_scale=None,
               # Stage 4: class-conditioning options
               class_id=None, null_class_id=None, cfg_w_class=None,
               # Observation projection options
               obs_values_2d=None, obs_mask_2d=None,
               projection_mode='relaxed',
               projection_alpha_schedule='quadratic',
               projection_alpha_power=2.0,
               projection_alpha_min=0.0,
               projection_alpha_max=1.0,
               final_hard_obs=False,
               # Convexity projection options
               use_convexity_projection=False,
               convexity_alpha_schedule='quadratic',
               convexity_alpha_power=2.0,
               convexity_alpha_min=0.0,
               convexity_alpha_max=0.5,
               # Audit fixes
               mask_initial_noise=True,
               norm_params=None,
               # Smoothness deconvolution and endpoint readout
               deconv_lambda=0.0,
               readout_t=None):
        """
        Unified ODE sampler — handles all sampling modes.

        ``mask_initial_noise`` zeroes the initial noise outside the admissible
        domain, matching the masked interpolant the network was trained on
        (legacy behaviour fed unmasked noise at the first velocity call).
        ``norm_params`` lets the convexity projection act in physical units.

        ``deconv_lambda`` (λ > 0) replaces every network velocity by
        (I + λG) v (:func:`smoothness_deconvolution`), inverting the shrinkage
        that the training smoothness penalty ``--lambda_smooth λ`` imposes on
        the loss-optimal velocity; pass the checkpoint's ``lambda_smooth``.
        ``readout_t`` = t_r in [0, 1) integrates the ODE only to t_r (whole
        steps of 1/n_steps, then one partial step when t_r is off the grid)
        and reads the endpoint off the straight path in one step,
        x1 = x(t_r) + (1 − t_r) · v(x(t_r), t_r), with v deconvolved when
        ``deconv_lambda`` > 0 and guided under CFG; the observation /
        convexity projections of a step ending at t = 1 follow as usual.
        The defaults (``deconv_lambda=0.0``, ``readout_t=None``) are the
        legacy sampler, bit for bit.

        Modes (determined by which optional args are provided):
          - Basic:       no obs, no CFG → plain Euler/midpoint
          - Conditioned: obs provided, no CFG → ODE + observation projection
          - CFG:         null_cond + guidance_scale, no obs → guided Euler
          - CFG+cond:    all provided → guided Euler + observation projection

        Args:
            model: velocity network v_theta(x_t, t, c)
            shape: (B, 1, H, W) output shape
            cond_channels: (B, 3, H, W) conditioning [domain_mask, obs_W, obs_mask]
            domain_mask: (B, 1, H, W) admissibility mask
            n_steps: number of ODE integration steps
            method: 'euler' or 'midpoint' (ignored when CFG is active)
            verbose: print progress
            null_cond_channels: (B, 3, H, W) for CFG (observations zeroed)
            guidance_scale: CFG weight (>= 1.0)
            obs_values_2d: (B, 1, H, W) observed values for projection
            obs_mask_2d: (B, 1, H, W) observation mask for projection
            projection_mode: 'hard' or 'relaxed'
            projection_alpha_*: relaxed projection schedule parameters
            final_hard_obs: force hard replacement at final step
            deconv_lambda: smoothness-deconvolution weight (0 = off, legacy)
            readout_t: endpoint-readout time (None = integrate to t = 1, legacy)

        Returns:
            x: (B, 1, H, W) generated samples
        """
        B = shape[0]
        dt = 1.0 / n_steps
        n_full = n_steps
        _check_deconv_lambda(deconv_lambda)
        if readout_t is not None:
            readout_t = float(readout_t)
            if not 0.0 <= readout_t < 1.0:
                raise ValueError(f"readout_t must lie in [0, 1), got {readout_t}")
            n_full = min(n_steps, int(np.floor(readout_t * n_steps + 1e-9)))
        x = torch.randn(shape, device=self.device)
        if mask_initial_noise and domain_mask is not None:
            x = x * domain_mask

        use_cfg = (guidance_scale is not None and null_cond_channels is not None)
        use_obs = (obs_values_2d is not None and obs_mask_2d is not None
                   and bool((obs_mask_2d > 0).any().item()))

        # Cache initial noise at observed locations
        x0_obs = x * obs_mask_2d if use_obs else None

        # Respect the requested integration method (cfg_sample defaults to 'euler')
        effective_method = method

        def step(x, t_val, h, t_next, step_method):
            """One ODE step of size h from t_val, then the projections at t_next."""
            v = self._compute_velocity(
                model, x, t_val, h, cond_channels, domain_mask, B,
                method=step_method,
                null_cond_channels=null_cond_channels if use_cfg else None,
                guidance_scale=guidance_scale if use_cfg else None,
                class_id=class_id,
                null_class_id=null_class_id,
                cfg_w_class=cfg_w_class,
                deconv_lambda=deconv_lambda,
            )

            x = x + h * v

            if use_obs:
                x = self._apply_observation_projection(
                    x, t_next, x0_obs, obs_values_2d, obs_mask_2d,
                    domain_mask, projection_mode, projection_alpha_schedule,
                    projection_alpha_power, projection_alpha_min,
                    projection_alpha_max,
                )
            else:
                x = x * domain_mask

            if use_convexity_projection:
                # Apply after observation projection — observations are hard truth,
                # convexity adapts to accommodate them.
                x = self._apply_convexity_projection(
                    x, t_next, domain_mask,
                    convexity_alpha_schedule=convexity_alpha_schedule,
                    convexity_alpha_power=convexity_alpha_power,
                    convexity_alpha_min=convexity_alpha_min,
                    convexity_alpha_max=convexity_alpha_max,
                    norm_params=norm_params,
                )
            return x

        for i in range(n_full):
            t_val = i / n_steps
            x = step(x, t_val, dt, (i + 1) / n_steps, effective_method)

            if verbose and i % max(1, n_steps // 5) == 0:
                label = "CFG+cond" if (use_cfg and use_obs) else \
                        "CFG" if use_cfg else \
                        f"Conditioned {effective_method}" if use_obs else \
                        effective_method.capitalize()
                print(f"  {label} step {i}/{n_steps}")

        if readout_t is not None:
            t_r = n_full / n_steps
            if readout_t - t_r > 1e-9:
                # Off-grid readout time: one partial step onto t_r.
                x = step(x, t_r, readout_t - t_r, readout_t, effective_method)
                t_r = readout_t
            # Endpoint readout along the straight path from x(t_r).
            x = step(x, t_r, 1.0 - t_r, 1.0, 'euler')
            if verbose:
                print(f"  endpoint readout from t = {t_r:.4f}")

        # Final hard observation enforcement
        if use_obs and (projection_mode == 'hard' or final_hard_obs):
            x = obs_mask_2d * obs_values_2d + (1.0 - obs_mask_2d) * x

        return x * domain_mask

    # ----------------------------------------------------------------
    # Backward-compatible wrappers (thin delegates to sample())
    # ----------------------------------------------------------------

    @torch.no_grad()
    def euler_sample(self, model, shape, cond_channels, domain_mask,
                     n_steps=10, verbose=False, mask_initial_noise=True,
                     deconv_lambda=0.0, readout_t=None):
        """Euler method ODE integration from t=0 to t=1."""
        return self.sample(model, shape, cond_channels, domain_mask,
                           n_steps=n_steps, method='euler', verbose=verbose,
                           mask_initial_noise=mask_initial_noise,
                           deconv_lambda=deconv_lambda, readout_t=readout_t)

    @torch.no_grad()
    def midpoint_sample(self, model, shape, cond_channels, domain_mask,
                        n_steps=10, verbose=False, mask_initial_noise=True,
                        deconv_lambda=0.0, readout_t=None):
        """Midpoint method (2nd order) ODE integration."""
        return self.sample(model, shape, cond_channels, domain_mask,
                           n_steps=n_steps, method='midpoint', verbose=verbose,
                           mask_initial_noise=mask_initial_noise,
                           deconv_lambda=deconv_lambda, readout_t=readout_t)

    @torch.no_grad()
    def conditioned_sample(self, model, shape, cond_channels,
                           obs_values_2d, obs_mask_2d, domain_mask,
                           n_steps=10, method='midpoint', verbose=False,
                           projection_mode='relaxed',
                           projection_alpha_schedule='quadratic',
                           projection_alpha_power=2.0,
                           projection_alpha_min=0.0,
                           projection_alpha_max=1.0,
                           final_hard_obs=False,
                           use_convexity_projection=False,
                           convexity_alpha_schedule='quadratic',
                           convexity_alpha_power=2.0,
                           convexity_alpha_min=0.0,
                           convexity_alpha_max=0.5,
                           # Stage 4: class-conditioning
                           class_id=None, null_class_id=None,
                           cfg_w_class=None,
                           # Audit fixes
                           mask_initial_noise=True, norm_params=None,
                           deconv_lambda=0.0, readout_t=None):
        """Conditioned sampling with observation projection at each ODE step.

        Stage 4: ``class_id`` / ``null_class_id`` / ``cfg_w_class``
        enable per-family class-conditional inference with
        classifier-free guidance. When ``class_id`` is ``None``, the
        model falls back to the null token (bit-identical to Stage 3
        with a zero-init class embedding).

        ``deconv_lambda`` / ``readout_t``: see :meth:`sample` (defaults are
        the legacy sampler, bit for bit).
        """
        return self.sample(
            model, shape, cond_channels, domain_mask,
            n_steps=n_steps, method=method, verbose=verbose,
            obs_values_2d=obs_values_2d, obs_mask_2d=obs_mask_2d,
            projection_mode=projection_mode,
            projection_alpha_schedule=projection_alpha_schedule,
            projection_alpha_power=projection_alpha_power,
            projection_alpha_min=projection_alpha_min,
            projection_alpha_max=projection_alpha_max,
            final_hard_obs=final_hard_obs,
            use_convexity_projection=use_convexity_projection,
            convexity_alpha_schedule=convexity_alpha_schedule,
            convexity_alpha_power=convexity_alpha_power,
            convexity_alpha_min=convexity_alpha_min,
            convexity_alpha_max=convexity_alpha_max,
            class_id=class_id,
            null_class_id=null_class_id,
            cfg_w_class=cfg_w_class,
            mask_initial_noise=mask_initial_noise,
            norm_params=norm_params,
            deconv_lambda=deconv_lambda,
            readout_t=readout_t,
        )

    @torch.no_grad()
    def cfg_sample(self, model, shape, cond_channels, null_cond_channels,
                   domain_mask, guidance_scale=2.0, n_steps=10,
                   method='midpoint', verbose=False, mask_initial_noise=True,
                   deconv_lambda=0.0, readout_t=None):
        """Classifier-free guidance ODE integration."""
        return self.sample(
            model, shape, cond_channels, domain_mask,
            n_steps=n_steps, method=method, verbose=verbose,
            null_cond_channels=null_cond_channels,
            guidance_scale=guidance_scale,
            mask_initial_noise=mask_initial_noise,
            deconv_lambda=deconv_lambda, readout_t=readout_t,
        )

    @torch.no_grad()
    def cfg_conditioned_sample(self, model, shape, cond_channels,
                               null_cond_channels, obs_values_2d,
                               obs_mask_2d, domain_mask,
                               guidance_scale=2.0, n_steps=10,
                               method='midpoint', verbose=False,
                               projection_mode='relaxed',
                               projection_alpha_schedule='quadratic',
                               projection_alpha_power=2.0,
                               projection_alpha_min=0.0,
                               projection_alpha_max=1.0,
                               final_hard_obs=False, mask_initial_noise=True,
                               deconv_lambda=0.0, readout_t=None):
        """Classifier-free guidance with observation projection."""
        return self.sample(
            model, shape, cond_channels, domain_mask,
            n_steps=n_steps, method=method, verbose=verbose,
            null_cond_channels=null_cond_channels,
            guidance_scale=guidance_scale,
            obs_values_2d=obs_values_2d, obs_mask_2d=obs_mask_2d,
            projection_mode=projection_mode,
            projection_alpha_schedule=projection_alpha_schedule,
            projection_alpha_power=projection_alpha_power,
            projection_alpha_min=projection_alpha_min,
            projection_alpha_max=projection_alpha_max,
            final_hard_obs=final_hard_obs,
            mask_initial_noise=mask_initial_noise,
            deconv_lambda=deconv_lambda, readout_t=readout_t,
        )
