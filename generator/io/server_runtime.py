"""Project the shared configuration into strict native parameters and execute fresh histories."""

from pathlib import Path
import os, subprocess


def parameter_file(config, path):
    from .model import parameters

    Path(path).write_text(parameters(config))


def environment(config):
    e = os.environ.copy()
    sv = config["server"]
    libs = [str(Path(sv[k]) / "lib") for k in ("pythia8_root", "lhapdf_root")]
    existing = [p for p in e.get("LD_LIBRARY_PATH", "").split(":") if p]
    e["LD_LIBRARY_PATH"] = ":".join(dict.fromkeys(libs + existing))
    e["PYTHIA8DATA"] = str(Path(sv["pythia8_root"]) / "share/Pythia8/xmldoc")
    e["LHAPDF_DATA_PATH"] = config["inputs"]["pdf_data_path"]
    return e


def execute(command, log, config, cwd=None):
    with Path(log).open("w") as f:
        r = subprocess.run(
            [str(x) for x in command],
            stdout=f,
            stderr=subprocess.STDOUT,
            env=environment(config),
            cwd=cwd,
        )
    if r.returncode:
        raise RuntimeError(f"Native stage failed ({r.returncode}); preserved log: {log}")
