from matplotlib.widgets import Slider
from numpy.typing import NDArray
from services.data_handling import DataHandler
from typing import Any, cast
import matplotlib.pyplot as _plt
import numpy as np

plt = cast(Any, _plt)

DIRECTORY = "Data/"
OMEGA_HALFMAX = 1.36976


def time_evolution_plot(data: DataHandler):

    times = data.times
    temps = data.temps
    length = data.length

    x_positions = np.linspace(0., length, temps.shape[1])
    fig, ax = plt.subplots(figsize = (10, 6))
    [profile_line] = ax.plot(x_positions, temps[0])
    ax.set_xlabel("Position [m]")
    ax.set_ylabel("Temperature [K]")
    min_temp, max_temp = np.min(temps), np.max(temps)
    temp_diff = max_temp - min_temp
    ax.set_ylim(min_temp - temp_diff/10, max_temp+temp_diff/10)
    ax.set_title(f"Temperature Profile at t = {times[0]:.6g}s")
    ax.grid(True)

    slider_ax = fig.add_axes((0.2, 0.02, 0.6, 0.05))
    time_slider = Slider(
        ax = slider_ax,
        label = "Time Index",
        valmin = 0,
        valmax = len(times) - 1,
        valinit = 0,
        valstep = 1
    )

    def update(val: float):

        index = int(time_slider.val)
        profile_line.set_ydata(temps[index])
        ax.set_title(f"Temperature Profile at t = {times[index]:.6g}s")
        fig.canvas.draw_idle()

    time_slider.on_changed(update)
    plt.show()


def front_and_back_temp_plot(data: DataHandler, show_extrema: bool=False):

    _fig, ax = plt.subplots(figsize=(10, 6))
    # ax.set_title("Temperature Evolution at Front and Rear of Sample")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature [K]")

    ax.plot(data.times, data.temps[:, 0], label="Front")
    ax.plot(data.times, data.temps[:, -1], label="Rear")

    if show_extrema:
        ax.scatter(data.extrema[:, 0, 0], data.extrema[:, 0, 1], color="Red", s=20, zorder=5, marker="x")
        ax.scatter(data.extrema[:, 0, 6], data.extrema[:, 0, 7], color="Blue", s=20, zorder=5, marker="x")

        ax.scatter(data.extrema[:, -1, 0], data.extrema[:, -1, 1], color="Red", s=20, zorder=5, marker="x")
        ax.scatter(data.extrema[:, -1, 2], data.extrema[:, -1, 3], color="Green", s=20, zorder=5, marker="x")
        ax.scatter(data.extrema[:, -1, 6], data.extrema[:, -1, 7], color="Blue", s=20, zorder=5, marker="x")

    temps = data.temps[:, np.array([0, -1])]
    min_temp = np.min(temps)
    max_temp = np.max(temps)
    temp_diff = max_temp - min_temp
    ax.set_ylim(min_temp - temp_diff/10, max_temp + temp_diff/10)
    ax.grid(True)
    plt.show()


def position_plot(data: DataHandler):

    times = data.times
    temps = data.temps
    dx = data.length / (temps.shape[1] - 1)

    
    t_points = np.linspace(0., np.max(times), len(times))
    fig, ax = plt.subplots(figsize = (10, 6))
    [profile_line] = ax.plot(t_points, temps[:, 0])
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Temperature [K]")

    min_temp, max_temp = np.min(temps), np.max(temps)
    temp_diff = max_temp - min_temp
    ax.set_ylim(min_temp - temp_diff/10, max_temp + temp_diff/10)
    ax.set_title(f"Temperature evolution at x = 0mm")

    slider_ax = fig.add_axes((0.2, 0.02, 0.6, 0.05))
    pos_slider = Slider(
        ax = slider_ax,
        label = "Position Index",
        valmin = 0,
        valmax = temps.shape[1] - 1,
        valinit = 0,
        valstep = 1
    )

    def update(val: float):

        index = int(pos_slider.val)
        profile_line.set_ydata(temps[:, index])
        ax.set_title(f"Temperature Profile at x = {(1000*dx*index):.2f}mm")
        fig.canvas.draw_idle()

    pos_slider.on_changed(update)
    plt.show()


def _lfa_fourier(x_space: NDArray[np.float64], num_terms: int) -> NDArray[np.float64]:

    fourier_approx = np.ones_like(x_space)
    for n in range(1, num_terms+1):
        fourier_approx += 2 * (-1)**n * np.exp(-n**2 * x_space)
    return fourier_approx


def flash_analysis_plot(data: DataHandler, plot_title: str | None = None):

    _fig, ax = plt.subplots(figsize=(10, 6))

    if plot_title is not None:
        plt.title(f"{plot_title}")

    ax.set_xlabel("Characteristic Time")
    ax.set_ylabel("Characteristic Temperature")

    def time_to_nondim(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return x * np.pi**2 * data.diff / (data.length**2)

    def nondim_to_time(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return x * data.length**2 / (np.pi**2 * data.diff)

    times = data.times
    nondim_times = time_to_nondim(times.copy())

    temps = data.temps - np.full_like(data.temps, data.init_temp)
    max_rear_temp = np.max(temps[:, -1])
    nondim_rear_temps = temps[:, -1] / max_rear_temp

    omega_halfmax = np.interp(0.5, nondim_rear_temps, nondim_times)
    analytical = _lfa_fourier(nondim_times, 100)

    nondim_deviation = omega_halfmax - OMEGA_HALFMAX
    deviation = float(nondim_to_time(np.array(nondim_deviation)))

    # ax.plot(nondim_times, nondim_rear_temps, label="Rear Temperature Evolution", marker="o", markersize=3)
    ax.plot(nondim_times, nondim_rear_temps, label="Rear Temperature Evolution")
    ax.plot(nondim_times, analytical, label="Analytical Solution")
    secax = ax.secondary_xaxis("top", functions=(nondim_to_time, time_to_nondim))
    secax.set_xlabel("Raw Time [s]")
    plt.axvline(x=omega_halfmax, color="red", label=f"halfmax = {omega_halfmax:.3f}")
    plt.axvline(x=OMEGA_HALFMAX, color="green", label=f"LFA halfmax = {OMEGA_HALFMAX}")

    plt.plot([], [], label=f"Deviation = {deviation:.3e}s")

    plt.legend()
    plt.tight_layout()
    ax.set_xlim(0., 4*omega_halfmax)
    ax.set_ylim(0, 1)
    ax.grid(True)
    plt.show()


def nondim_cycling_plot(data: DataHandler, plot_title: str | None = None, amp_threshold: float = 0.05):

    conv_index = data.conv_tick
    times = data.times[conv_index:].copy()
    temps = data.temps[conv_index:].copy()

    def time_to_nondim(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.pi**2 * data.diff * x / (data.length**2)

    def nondim_to_time(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return data.length**2 * x / (np.pi**2 * data.diff)

    min_time: float = times[0]
    times -= min_time
    nondim_times = time_to_nondim(times)

    temps_front = temps[:, 0]
    front_fit = np.polyfit(times, temps_front, deg=1)
    temps_front -= np.polyval(front_fit, times)
    nd_temps_front = (
        (temps_front - np.min(temps_front))
        / (np.max(temps_front) - np.min(temps_front))
    )

    temps_rear = temps[:, -1]
    rear_fit = np.polyfit(times, temps_rear, deg=1)
    temps_rear -= np.polyval(rear_fit, times)
    nd_temps_rear = (
        (temps_rear - np.min(temps_rear))
        / (np.max(temps_rear) - np.min(temps_rear))
    )

    _fig, ax = plt.subplots(3, figsize=(10, 6))

    if plot_title is not None:
        plt.suptitle(plot_title)

    ax[0].set_title("Front and Rear Characteristic Temperature Evolution", loc="left")
    ax[0].set_xlabel("Characteristic Time")
    ax[0].set_ylabel("Characteristic Temperature")
    ax[0].plot(nondim_times, nd_temps_front, label="Front")
    ax[0].plot(nondim_times, nd_temps_rear, label="Rear")
    ax[0].legend()

    secax = ax[0].secondary_xaxis("top", functions=(nondim_to_time, time_to_nondim))
    secax.set_xlabel("Raw Time [s]")


    n = len(nondim_times)
    dt = nondim_times[1] - nondim_times[0]
    assert np.allclose(np.diff(nondim_times), dt)
    frequencies = cast(np.ndarray, np.fft.rfftfreq(n, dt))

    fft_front = np.fft.rfft(nd_temps_front - np.mean(nd_temps_front))
    fft_rear = np.fft.rfft(nd_temps_rear - np.mean(nd_temps_rear))

    amp_front = 2*np.abs(fft_front)/n
    amp_front[0] /= 2
    amp_rear = 2*np.abs(fft_rear)/n
    amp_rear[0] /= 2
    if n%2 == 0:
        amp_front[-1] /= 2
        amp_rear[-1] /= 2

    phase_diff = np.angle(fft_rear * np.conj(fft_front))
    valid = (
        (frequencies > 0)
        & (amp_front > amp_threshold * np.max(amp_front))
        & (amp_rear > amp_threshold * np.max(amp_rear))
    )

    fund_freq = data.length**2 / (np.pi**2 * data.diff * data.period)

    ax[1].set_title("Front and Rear Frequency Analysis", loc="left")
    ax[1].set_xlabel("Frequency [1/tau]")
    ax[1].set_ylabel("Signal Amplitude")
    ax[1].axvline(x=fund_freq, color="red")
    ax[1].plot(frequencies, amp_front, label="Front")
    ax[1].plot(frequencies, amp_rear, label="Rear")

    ax[2].set_title("Phase Difference between Front and Rear", loc="left")
    ax[2].set_xlabel("Frequency [1/tau]")
    ax[2].sharex(ax[1])
    ax[2].plot(frequencies, np.full_like(frequencies, 0), "|", color="gray", markersize=5, alpha=0.35)
    ax[2].set_ylabel("Phase Difference [rad]")
    ax[2].set_ylim(-np.pi, np.pi)
    ax[2].axvline(x=fund_freq, color="red", label="Fundamental Frequency")
    ax[2].axhline(y=0, color="black", linewidth=plt.rcParams["axes.linewidth"])
    ax[2].bar(frequencies[valid], phase_diff[valid], width=frequencies[1]-frequencies[0], align="center")
    ax[2].legend()

    plt.tight_layout()
    plt.show()