from services.data_handling import DataHandler
from typing import Any, cast
import matplotlib.pyplot as _plt
import numpy as np

plt = cast(Any, _plt)

DIRECTORY = "Data/"
OMEGA_HALFMAX = 1.38


def nondim_temp_plot(filename: str, plot_title: str | None = None):


    data = DataHandler(filename)
    data.load_data()

    _fig, ax = plt.subplots(figsize=(10, 6))

    if plot_title is not None:
        plt.title(f"{plot_title}")

    ax.set_xlabel("Characteristic Time")
    ax.set_ylabel("Characteristic Temperature")

    nondim_times = data.times * np.pi**2 * data.diff / (data.length**2)
    temps = data.temps - data.init_temps

    max_rear_temp = np.max(temps[:, -1])
    nondim_rear_temps = temps[:, -1] / max_rear_temp

    mask = nondim_rear_temps >= 0.5
    omega_halfmax = nondim_times[np.argmax(mask)]

    ax.plot(nondim_times, nondim_rear_temps, label="Rear Temperature Evolution")
    plt.axvline(x=omega_halfmax, color="red", label=f"halfmax = {omega_halfmax:.3f}")
    plt.axvline(x=OMEGA_HALFMAX, color="green", label=f"LFA halfmax = {OMEGA_HALFMAX}")

    plt.legend()
    ax.set_xlim(0., 4*omega_halfmax)
    ax.set_ylim(0, 1)
    ax.grid(True)
    plt.show()