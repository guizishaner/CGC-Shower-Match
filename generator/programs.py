"""Native parameter files, process environment and CMake execution."""

import math
import os
import subprocess
from pathlib import Path

MODEL = "confirmed_native_P8_own_PB_LCsub_exactCF_20261118"


def check_target_evolution(config):
    """Validate the target model and shared Sudakov settings."""
    if config["target"]["model"] != "MGBW":
        raise ValueError("The production dipole provider requires the MGBW target")
    shower = config["shower"]
    k_min = shower.get("pb_kT_min_GeV")
    if (shower.get("pb_beta0") != 0.75
            or type(k_min) not in (int, float) or not math.isfinite(k_min) or k_min <= 0):
        raise ValueError("The configured Sudakov requires g2=0, beta0=0.75 and a positive kT minimum")


def parameters(config):
    check_target_evolution(config)
    scales = config["scales"]
    gbw = config["target"]["gbw"]
    shower = config["shower"]
    alpha = config["inputs"]["alpha_s"]
    values = dict(
        sqrt_s=config["collision"]["sqrt_s_GeV"],
        pdf_set=config["inputs"]["pdf_set"],
        pdf_member=config["inputs"]["pdf_member"],
        Q_stop_I=scales["Q_stop_I_GeV"],
        Q_stop_F=scales["Q_stop_F_GeV"],
        gbw_Q0_sq_GeV2=gbw["Q0_sq_GeV2"],
        gbw_fit_x0=gbw["fit_x0"],
        gbw_lambda=gbw["lambda"],
        primordial_sigma=shower["primordial_sigma_component_GeV"],
        alpha_mz=alpha["alpha_mz"],
        alpha_order=alpha["order"],
        alpha_nfmax=alpha["nfmax"],
        alpha_cmw=int(alpha["cmw"]),
        alpha_max=alpha["alpha_max"],
        **config["native"],
    )
    values["pb_beta0"] = shower["pb_beta0"]
    values["pb_kT_min_GeV"] = shower["pb_kT_min_GeV"]
    for name, key in [
        ("eta", "eta"),
        ("trigger_pt", "trigger_pt"),
        ("associate_pt", "associate_pt"),
    ]:
        for suffix, v in zip(["min", "max"], config["measurement"][key]):
            values[name + "_" + suffix] = v
    lines = [str(k) + "\t" + str(v) for k, v in values.items()]
    for setting in config["pythia"]["shower_settings"]:
        name, _, value = setting.partition("=")
        if name.strip() == "SpaceShower:pT0Ref" and float(value) == 0.0:
            # PYTHIA requires the force syntax for a zero ISR screening reference scale.
            setting = "SpaceShower:pT0Ref force= 0."
        lines.append("pythia_setting\t" + setting)
    lines.extend("pythia_setting\t" + setting for setting in config["pythia"]["particle_settings"])
    return "\n".join(lines) + "\n"


def fragmentation(config):
    lines = list(config["pythia"]["fragmentation_settings"])
    alpha = config["inputs"]["alpha_s"]
    native = config["native"]
    for prefix in ["SpaceShower:", "TimeShower:"]:
        lines.extend(
            [
                prefix + "alphaSvalue = " + str(alpha["alpha_mz"]),
                prefix + "alphaSorder = " + str(alpha["order"]),
                prefix + "alphaSuseCMW = off",
            ]
        )
    lines.extend(
        [
            "TimeShower:alphaSmax = " + str(alpha["alpha_max"]),
            "TimeShower:pTmin = " + str(config["scales"]["Q_stop_F_GeV"]),
            "ColourReconnection:reconnect = off",
            "ColourReconnection:forceHadronLevelCR = off",
            *[str(i) + ":m0 = 0" for i in [1, 2, 3]],
            "4:m0 = " + str(native["shower_charm_mass_GeV"]),
            "5:m0 = " + str(native["shower_bottom_mass_GeV"]),
            *config["pythia"]["particle_settings"],
        ]
    )
    return "\n".join(lines) + "\n"


def parameter_file(config, path):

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
