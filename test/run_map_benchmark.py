"""Time two identical MAP runs, configuring devices before importing JAX.

Example:
    python -m test.run_map_benchmark --site-variant pmap --report /tmp/map.json \
      --alignment porB3_aligned.fasta --omega-mode per-site --cpus 8 \
      --max-it 100 --fixed-iterations --exclude-invariant --output-jax /tmp/map

The first run includes compilation; the second measures the warmed optimizer.
Benchmark-only switches are removed before parsing the ordinary CLI options.
"""

import argparse
import json
import logging
import os
from pathlib import Path
import resource
import sys
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--site-variant", choices=("production", "pmap", "vmap"), default="production")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check-map-reference", action="store_true")
    benchmark, cli_args = parser.parse_known_args()
    sys.argv = [sys.argv[0], *cli_args]
    from tombombadil.__main__ import configure_jax_for_options, get_options, main as cli_main
    options = get_options()
    if options.platform != "cpu" or options.fit_method != "map":
        parser.error("This benchmark requires CPU MAP")
    if options.fit_replicates != 1 or options.diagnostic_fixed_params:
        parser.error("This benchmark requires one MAP replicate without fixed-parameter diagnostics")
    if benchmark.site_variant == "pmap" and options.omega_mode != "per-site":
        parser.error("The pmap MAP trial requires per-site omega; scalar initial-point gradients failed checks")
    configure_jax_for_options(options)
    # Both site mappers see the same devices; the vmap control uses only one.
    expected_devices = options.cpus if options.omega_mode == "per-site" else 1
    from tombombadil.device import _host_device_count_flags
    os.environ["XLA_FLAGS"] = _host_device_count_flags(
        os.environ.get("XLA_FLAGS", ""), expected_devices)

    import jax
    import numpy as np
    from tombombadil import sample
    from test.site_benchmark_variants import install_variant, make_variant
    devices = jax.local_devices(backend="cpu")
    assert len(devices) == expected_devices, devices
    original_density = sample.make_log_density_fn
    if benchmark.site_variant == "pmap":
        source = Path(sample.__file__).read_text()
        install_variant(make_variant("pmap", source=source))
    elif benchmark.site_variant == "vmap":
        def vmap_density(*args, **kwargs):
            return original_density(*args, **dict(kwargs, site_devices=None))
        sample.make_log_density_fn = vmap_density
    original = sample._run_map_replicates
    report = {"variant": benchmark.site_variant, "cpus": options.cpus,
              "device_count": len(devices), "devices": list(map(str, devices)),
              "nproc": os.environ.get("NPROC"), "xla_flags": os.environ.get("XLA_FLAGS"),
              "jax_version": jax.__version__, "arguments": vars(options)}

    class StartupTiming(logging.Handler):
        def emit(self, record):
            if record.msg == "MAP startup: %.3f seconds":
                self.seconds = record.args[0]

    def timed(*args, **kwargs):
        # Identical progress/reporting cost for both optimizer passes.
        kwargs = dict(kwargs, progress=False)
        for label in ("warmup", "optimization"):
            timing = StartupTiming()
            logging.getLogger().addHandler(timing)
            try:
                started = perf_counter()
                result = original(*args, **kwargs)
                jax.block_until_ready(result)
                elapsed = perf_counter() - started
            finally:
                logging.getLogger().removeHandler(timing)
            report[label + "_seconds"] = elapsed
            report[label + "_startup_seconds"] = timing.seconds
            print(f"MAP_{label.upper()}_SECONDS={elapsed:.6f}", flush=True)
        params, best, metadata = result
        report.update(objective=float(metadata[best]["objective"]),
                      n_steps=int(metadata[best]["n_steps"]),
                      objective_history=metadata[best]["objective_history"],
                      natural_params={k: np.asarray(sample.positive_transform(v)).tolist()
                                      for k, v in params[best].items()})
        return result

    sample._run_map_replicates = timed
    try:
        cli_main()
    finally:
        sample._run_map_replicates = original
        sample.make_log_density_fn = original_density
    # ru_maxrss is bytes on macOS and KiB on Linux; includes both passes and CLI output.
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024)
    if benchmark.check_map_reference:
        ref = json.loads(Path("test/fixtures/porB3_per_site_map.json").read_text())
        tolerance = ref["tolerance"]
        try:
            np.testing.assert_allclose(report["objective"], ref["log_likelihood"], **tolerance)
            for key, expected in dict(ref["gtr"], omega=ref["omega"]).items():
                np.testing.assert_allclose(report["natural_params"][key], expected, **tolerance)
            report["map_reference"] = "passed"
        except AssertionError as error:
            report.update(map_reference="failed", status="failed", failure=str(error))
    if benchmark.report:
        benchmark.report.write_text(json.dumps(report, indent=2) + "\n")
    if report.get("status") == "failed":
        raise SystemExit("MAP reference check failed; see report")


if __name__ == "__main__":
    main()
