import numpy as np
from scipy.constants import epsilon_0 as e0
from scipy.integrate import solve_bvp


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
