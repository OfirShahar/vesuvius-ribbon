"""Run the default comparison and the PHerc0211 sensitivity test offline."""
import argparse
from pathlib import Path
import subprocess
import sys
from .community import CASES, key


def run(inputs, data, solver, dest):
    def call(module, *args):
        subprocess.run(
            [sys.executable, "-m", "benchmark." + module, *map(str, args)], check=True
        )

    call("cache", inputs, data)
    dest.mkdir(parents=True, exist_ok=False)
    local = dest / "local"
    call("community", "ribbon", inputs, data, solver, local)
    for variant, opts in [("default", []), ("calibrated", ["--published-axis"])]:
        combined = dest / variant
        combined.mkdir()
        for o, r, c in CASES:
            for sign in (1, -1):
                name = key(o, r, c, sign)
                job = dest / (variant + "-" + name)
                if opts and o != "0211":
                    source = (dest / "default" / name).resolve()
                else:
                    call(
                        "community",
                        "recto",
                        inputs,
                        data,
                        solver,
                        job,
                        *opts,
                        "--only",
                        name
                    )
                    source = (job / name).resolve()
                (combined / name).symlink_to(source, target_is_directory=True)
        call(
            "matched",
            inputs,
            data,
            local,
            combined,
            dest / ("report-" + variant),
            "--render",
            *opts
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("inputs", "data", "solver", "dest"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
