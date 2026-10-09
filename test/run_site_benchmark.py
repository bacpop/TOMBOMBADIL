"""Fresh-process numerical checks for CPU site parallelism (not timing)."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, choices=(4, 8), required=True)
    parser.add_argument("--variant", choices=("baseline", "production", "pmap"), default="pmap")
    parser.add_argument("--action", choices=("check", "objective"), default="check")
    parser.add_argument("--alignment", default="porB3_aligned.fasta")
    parser.add_argument("--omega-mode", choices=("scalar", "per-site"), default="per-site")
    parser.add_argument("--params", choices=("initial", "fitted"), default="initial")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.reference and args.action != "objective":
        parser.error("--reference requires --action objective")
    from tombombadil.device import configure_platform
    configure_platform("cpu", cpus=args.cpus, force_cpu_devices=True)
    import jax
    import numpy as np
    from tombombadil import sample
    from tombombadil.alignment import count_codons
    from test.site_benchmark_variants import make_variant
    from test.site_benchmark_checks import check_variant, check_repeated_report
    assert jax.local_device_count() == args.cpus
    source = Path(sample.__file__).read_text()
    candidate = make_variant(args.variant, source=source if args.variant == "pmap" else None)
    if args.variant == "production":
        from functools import partial
        from types import SimpleNamespace
        candidate = SimpleNamespace(
            _variant_name="pmap",
            make_log_density_fn=partial(sample.make_log_density_fn,
                                        site_devices=tuple(jax.local_devices(backend="cpu"))),
        )
    if args.action == "check":
        report = check_variant(candidate, make_variant("baseline"))
    else:
        counts, _ = count_codons(args.alignment)
        n = counts.shape[1]
        pi = np.full(61, 1/61)
        params = sample.make_base_params(estimate_eta=True, n_sites=n, omega_mode=args.omega_mode)
        if args.params == "fitted":
            ref = json.loads(Path("test/fixtures/porB3_per_site_map.json").read_text())
            if args.omega_mode == "per-site" and n % len(ref["omega"]):
                raise ValueError("Fitted parameters require whole repeats of porB3")
            omega = np.tile(ref["omega"], n // len(ref["omega"])) if args.omega_mode == "per-site" else .5
            params = sample.natural_to_raw_params(dict(ref["gtr"], omega=omega), omega_mode=args.omega_mode)
        fn = candidate.make_log_density_fn(pi, *sample.prepare_likelihood_transforms(counts, pi),
            counts, sample.make_variable_site_mask(counts), include_invariant=False,
            aggregate="sum", prior_mode="stan_unconstrained", estimate_eta=True,
            eigen_jitter=True, omega_floor=True, omega_mode=args.omega_mode)
        value, gradient = jax.value_and_grad(fn)(params)
        report = {"n_sites": n, "objective": float(value),
                  "gradient": {k: np.asarray(v).tolist() for k,v in gradient.items()}}
    report["arguments"] = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    report["device_count"] = jax.local_device_count()
    if args.reference:
        try:
            report["repeated_max_abs_error"] = check_repeated_report(report, json.loads(args.reference.read_text()))
            report["status"] = "passed"
        except AssertionError as error:
            report.update(status="failed", failure=str(error))
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    if report.get("status") == "failed":
        raise SystemExit("Numerical checks failed; see report")


if __name__ == "__main__":
    main()
