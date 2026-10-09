"""Ordered site likelihoods, optionally sharded across explicit devices."""

import logging

import jax
import jax.numpy as jnp


def make_site_mapper(model_fn, *, omega_mode, n_sites, devices=None):
    """Use device chunks for per-site omega; retain vmap for scalar omega.

    Device selection is explicit so NUTS chain parallelism and library callers
    do not acquire an additional, nested pmap automatically.
    """
    axes = (None,) * 7 + (None if omega_mode == "scalar" else 0,) + (None,) * 5 + (1,)
    whole = jax.vmap(model_fn, in_axes=axes)
    if devices is None or omega_mode == "scalar":
        logging.info("Site likelihood: vmap on one device")
        return whole
    devices = tuple(devices)
    if not devices:
        raise ValueError("Site parallelism requires at least one device")
    if len(devices) == 1:
        logging.info("Site likelihood: vmap on one device")
        return whole
    return _pmap_sites(whole, omega_mode, n_sites, devices)


def _pmap_sites(whole, omega_mode, n_sites, devices):
    """Shard a vectorized likelihood; scalar sharding is diagnostic-only."""
    devices = tuple(devices)
    n_devices = len(devices)
    if n_sites < 1:
        raise ValueError("Site parallelism requires at least one site")
    logging.info("Site likelihood: pmap across %d %s devices",
                 n_devices, devices[0].platform.upper())
    chunk_size = (n_sites + n_devices - 1) // n_devices
    padding = chunk_size * n_devices - n_sites
    device_axes = (None,) * 7 + (None if omega_mode == "scalar" else 0,) + (None,) * 5 + (0,)
    parallel = jax.pmap(whole, in_axes=device_axes, devices=devices)

    def mapped(*args):
        args = list(args)
        # Valid duplicated inputs keep discarded lanes' derivatives finite.
        counts = jnp.pad(args[13].T, ((0, padding), (0, 0)), mode="edge")
        args[13] = counts.reshape(n_devices, chunk_size, -1).transpose(0, 2, 1)
        if omega_mode == "per-site":
            args[7] = jnp.pad(args[7], (0, padding), mode="edge").reshape(n_devices, chunk_size)
        # Remove padding before masks, reductions, and priors are applied.
        return parallel(*args).reshape(-1)[:n_sites]

    return mapped
