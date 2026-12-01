import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import epsilon_0 as e0
from scipy.constants import mu_0
from scipy.integrate import solve_bvp

ETA0 = np.sqrt(mu_0 / e0)

CONFIG = {
    "K": 12e-12,
    "e_ll": 19.5,
    "e_pd": 5.5,
    "n_o": 1.503,
    "n_e": 1.685,
    "d": 2e-6,
    "num_bragg": 9,
    "n_h": 2.13,
    "n_l": 1.44,
    "wv": 1550e-9,
    "n_s": 1.474,
    "cells": 100,
}

V_APP = [0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]


def config_equations(config, z, y):
    theta, dtheta, v, dv = y

    deps = config["e_ll"] - config["e_pd"]

    ddtheta = -(e0 * deps * np.sin(2 * theta) * dv**2) / (2 * config["K"])
    ddv = -(deps * np.sin(2 * theta) * dtheta * dv) / (
        config["e_pd"] + deps * np.sin(theta) ** 2
    )

    return np.vstack([dtheta, ddtheta, dv, ddv])


def equations(config):
    def prelim(z, y):
        return config_equations(config, z, y)

    return prelim


def vapp_boundary_conditions(vapp, ya, yb):
    return np.array([ya[0], yb[0], ya[2], yb[2] - vapp])


def boundary_conditions(vapp):
    def prelim(ya, yb):
        return vapp_boundary_conditions(vapp, ya, yb)

    return prelim


def z_mesh(config):
    return np.linspace(0, config["d"], config["cells"])


def y_guess(config, vapp):
    d = config["d"]
    z = z_mesh(config)
    phase = np.pi * z / d

    deps = config["e_ll"] - config["e_pd"]
    v_th = np.pi * np.sqrt(config["K"] / (e0 * deps))
    over_th = max(vapp / v_th - 1.0, 0.0)
    ampl = min(np.sqrt(over_th), np.pi / 2)

    theta = ampl * np.sin(phase)
    dtheta = ampl * (np.pi / d) * np.cos(phase)
    v = vapp * z / d
    dv = np.full_like(z, vapp / d)

    return np.vstack([theta, dtheta, v, dv])


def calc_n_eff(config, history):
    theta = history["theta"]
    n_o = config["n_o"]
    n_e = config["n_e"]

    n_eff = n_o * n_e / np.sqrt((n_o * np.cos(theta)) ** 2 + (n_e * np.sin(theta)) ** 2)
    return n_eff


def input_impedance(load_imp, char_imp, k, d):
    input_imp = (
        (load_imp + 1j * char_imp * np.tan(k * d))
        / (char_imp + 1j * load_imp * np.tan(k * d))
        * char_imp
    )

    return input_imp


def bragg_power_reflection_coeff_and_impedance(config, wavelength, load_imp=None):
    M = config["num_bragg"]
    n_h = config["n_h"]
    d_h = config["wv"] / (4 * n_h)
    n_l = config["n_l"]
    d_l = config["wv"] / (4 * n_l)
    n_a = config["n_s"]
    n_b = config["n_e"]  # on the boundary n_b = n_eff(0) = n_e

    imp = ETA0 / n_b if load_imp is None else load_imp
    n_curr = n_h
    d_curr = d_h
    for _ in range(M):
        eta_curr = ETA0 / n_curr
        k_curr = 2 * np.pi * n_curr / wavelength
        imp = input_impedance(imp, eta_curr, k_curr, d_curr)

        n_curr = n_l if n_curr == n_h else n_h
        d_curr = d_l if d_curr == d_h else d_h

    eta_a = ETA0 / n_a
    reflection_coeff = (imp - eta_a) / (imp + eta_a)
    return np.abs(reflection_coeff) ** 2, imp


def simulations(config, vapps):
    z = z_mesh(config)
    y = y_guess(config, 3.0)

    record = {
        "config": config,
        "z_mesh": z,
        "runs": [],
    }

    for vapp in vapps[::-1]:
        history = {
            "vapp": vapp,
            "max_angle": None,
            "angle_idx": None,
            "theta": None,
            "v": None,
        }

        sol = solve_bvp(
            equations(config),
            boundary_conditions(vapp),
            z,
            y,
            tol=1e-6,
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        y = sol.sol(z)
        theta = y[0]
        v = y[2]

        history["v"] = v
        history["theta"] = theta
        history["max_angle"] = np.max(np.rad2deg(theta))
        history["angle_idx"] = np.argmax(np.rad2deg(theta))
        record["runs"].append(history)

    record["runs"] = record["runs"][::-1]
    return record


def q31i(record):
    _, ax = plt.subplots()
    for history in record["runs"]:
        theta = history["theta"]
        vapp = history["vapp"]
        # v = history["v"]
        ax.plot(record["z_mesh"] * 1e6, np.rad2deg(theta), label=f"{vapp} V")

    ax.set_xlabel("z [μm]")
    ax.set_ylabel("θ [deg]")
    ax.locator_params(axis="both", nbins=12)
    ax.legend()
    plt.show()

    max_angles = []
    voltages_app = []
    _, ax = plt.subplots()
    for history in record["runs"]:
        max_angles.append(history["max_angle"])
        voltages_app.append(history["vapp"])
    ax.set_xlabel("V_app [V]")
    ax.set_ylabel("Maximum θ [deg]")
    ax.scatter(voltages_app, max_angles)
    ax.locator_params(axis="both", nbins=12)
    ax.grid()
    plt.show()


def q31ii(record):
    config = record["config"]
    z_um = record["z_mesh"] * 1e6

    _, ax = plt.subplots(layout="constrained")
    for history in record["runs"]:
        n_eff = calc_n_eff(config, history)
        vapp = history["vapp"]
        ax.plot(z_um, n_eff, label=f"{vapp} V")

    ax.set_xlabel("z [µm]")
    ax.set_ylabel(r"$n_\mathrm{eff}$")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


def q31iii(record):
    wavelength_nm = np.linspace(1000, 2000, 1001)
    reflectance, _ = bragg_power_reflection_coeff_and_impedance(
        record["config"], wavelength_nm * 1e-9
    )
    reflectance_db = 10 * np.log10(reflectance)

    _, ax = plt.subplots(layout="constrained")
    ax.plot(wavelength_nm, reflectance_db)
    ax.set_xlim(wavelength_nm[0], wavelength_nm[-1])
    ax.set_xlabel("Wavelength [nm]")
    ax.set_ylabel("Power reflectance [dB]")
    ax.grid()
    plt.show()


def q31iv(record):
    config = record["config"]
    wavelength_nm = np.linspace(1000, 2000, 1001)
    wavelength = wavelength_nm * 1e-9

    # liquid crystal
    dz = config["d"] / config["cells"]
    midpoints = np.arange(config["cells"] + 0.5) * dz

    eta_s = ETA0 / config["n_s"]
    _, bragg_imp = bragg_power_reflection_coeff_and_impedance(
        config, wavelength, load_imp=eta_s
    )
    for history in record["runs"]:
        input_imp = bragg_imp
        n_eff = calc_n_eff(config, history)
        n_midpoints = np.interp(midpoints, record["z_mesh"], n_eff)
        for n in n_midpoints:
            eta = ETA0 / n
            k = 2 * np.pi * n / wavelength_nm
            input_imp = input_impedance(input_imp, eta, k, dz)

        _, input_imp = bragg_power_reflection_coeff_and_impedance(
            config, wavelength, load_imp=input_imp
        )

        reflection_coeff = (input_imp - eta_s) / (input_imp + eta_s)
        transmission = 1 - np.abs(reflection_coeff) ** 2
        transmission_db = 10 * np.log10(transmission)


if __name__ == "__main__":
    record = simulations(CONFIG, V_APP)
    q31i(record)
    q31ii(record)
    q31iii(record)
