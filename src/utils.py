import numpy as np
from scipy.constants import epsilon_0 as e0
from scipy.constants import mu_0

ETA0 = np.sqrt(mu_0 / e0)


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
