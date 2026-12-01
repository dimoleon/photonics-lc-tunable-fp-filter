import matplotlib.pyplot as plt
import numpy as np

from sims import simulations
from utils import (
    ETA0,
    bragg_power_reflection_coeff_and_impedance,
    calc_n_eff,
    input_impedance,
)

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
    midpoints = (np.arange(config["cells"]) + 0.5) * dz

    eta_s = ETA0 / config["n_s"]
    _, bragg_imp = bragg_power_reflection_coeff_and_impedance(
        config, wavelength, load_imp=eta_s
    )

    _, ax = plt.subplots(layout="constrained")
    for history in record["runs"]:
        input_imp = bragg_imp
        n_eff = calc_n_eff(config, history)
        n_midpoints = np.interp(midpoints, record["z_mesh"], n_eff)
        for n in n_midpoints[::-1]:  # exit towards entrance
            eta = ETA0 / n
            k = 2 * np.pi * n / wavelength
            input_imp = input_impedance(input_imp, eta, k, dz)

        _, input_imp = bragg_power_reflection_coeff_and_impedance(
            config, wavelength, load_imp=input_imp
        )

        reflection_coeff = (input_imp - eta_s) / (input_imp + eta_s)
        transmission = 1 - np.abs(reflection_coeff) ** 2
        transmission_db = 10 * np.log10(transmission)
        vapp = history["vapp"]
        ax.plot(wavelength_nm, transmission_db, label=f"{vapp} V")

    ax.set(
        xlabel="Wavelength [nm]", ylabel="Power transmission [dB]", xlim=(1000, 2000)
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.show()


if __name__ == "__main__":
    record = simulations(CONFIG, V_APP)
    q31i(record)
    q31ii(record)
    q31iii(record)
    q31iv(record)
