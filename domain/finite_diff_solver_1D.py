# ###################
# Ian Janes
# Prof. Don Lipkin
# Finite Difference Solver class file
# ###################

import numpy as np
from domain.conductive_system_1D import ConductiveSystem1D
from domain.domain_constants import *
from numpy.typing import NDArray
from scipy.linalg import solve_banded
from services.data_handling import DataHandler
from services.snapshot_buffer_dataclass import SnapshotBuffer
from time import perf_counter

np.set_printoptions(linewidth=200, threshold=10, formatter={"float": lambda x: f"{x:8.3f}"})


# class FiniteDiffSolver1D:

#     def __init__(
#             self,
#             system: ConductiveSystem1D,
#             initial_temps: NDArray[np.float64] | None = None,
#             gas_temps: NDArray[np.float64] = np.array([[0.0, 298.15, 298.15]]),
#             htcs: NDArray[np.float64] = np.array([[0.0, 100., 100.]], dtype=np.float64),
#             period: float = 0.,
#             ambient_temp: float = 298.15,
#             spatial_res: int = 25,
#             min_sim_time: float = 0.0,
#             max_sim_time: float = 100.0,
#             diff_num: float = 0.1,
#             max_t_step_size: float = 1e-4,
#         ):

#         """
#         :param system: The conductive system to be solved.
#         :param initial_temps: The initial temperatures for the finite difference grid [K]. Default is None, which will initialize based on the system's ambient temperature.
#         :param gas_temps: The temperatures of the gas at the boundaries [K]. The first column is time and the second and third columns are the new constant gas temperatures introduced at that time. Default is room temperature (298.15 K) on both sides.
#         :param htcs: The heat transfer coefficients [W/m^2/K] at the boundaries. The first column is time and the second and third columns are the new constant coefficients introduced at that time. Default is 100 on both sides.
#         :param period: The period of the chop settings in seconds. Default is 0 corresponding to no chopping.
#         :param ambient_temp: The ambient temperature for the simulation [K].
#         :param spatial_res: The number of spatial points to use in the finite difference grid.
#         :param min_sim_time: The minimum simulation time to run the solver for [s].
#         :param max_sim_time: The maximum simulation time to run the solver for [s].
#         :param diff_num: The diffusion number (alpha * dt / dx^2) to use for numerical stability.
#         :param max_t_step_size: The maximum time step [s] that may be set. Stability may call for lower, but it may not be greater than this. Default is 1e-4.
#         """

#         self.system = system
#         self.gas_temperatures = gas_temps
#         self.heat_transfer_coefs = htcs
#         self.period = period
#         self.ambient_temperature = ambient_temp
#         self.spatial_resolution = spatial_res
#         self.initial_temperatures = initial_temps
#         self.min_simulation_time = min_sim_time
#         self.max_simulation_time = max_sim_time
#         self.diffusion_number = diff_num
#         self.max_t_step = max_t_step_size


#     ########################################
#     # Getters and Setters
#     ########################################


#     @property
#     def system(self) -> ConductiveSystem1D:

#         """
#         :return: The conductive system under analysis.
#         """

#         return self._system
    

#     @system.setter
#     def system(self, system: ConductiveSystem1D):

#         self._system = system
#         self._update_x_step()
    

#     @property
#     def gas_temperatures(self) -> NDArray[np.float64]:

#         """
#         :return: The temperatures of the gas at the boundaries [K].
#         """

#         return self._gas_temps
    

#     @gas_temperatures.setter
#     def gas_temperatures(self, temps: NDArray[np.float64]):

#         if temps.shape[1] != 3:
#             raise ValueError("Gas temperatures must be a 2D array with shape (N, 3).")
#         if not np.all(temps[:, 0] >= 0):
#             raise ValueError("Gas temperature times must be non-negative.")
#         if not np.all(temps[:, 1:] > 0):
#             raise ValueError("Gas temperatures must be positive.")
#         self._gas_temps = temps[temps[:, 0].argsort()]


#     @property
#     def heat_transfer_coefs(self) -> NDArray[np.float64]:

#         """
#         :return: The heat transfer coefficients [W/m^2/K] at the boundaries. The first column is time and the second and third columns are the new constant coefficients introduced at that time.
#         """

#         return self._htcs
    

#     @heat_transfer_coefs.setter
#     def heat_transfer_coefs(self, htcs: NDArray[np.float64]):

#         if htcs.shape[1] != 3:
#             raise ValueError("Heat transfer coefficient input must be a 2D array with shape (N, 3).")
#         if not np.all(htcs[:, 0] >= 0.):
#             raise ValueError("All given times must be non-negative.")
#         if not np.all(htcs[:, 1:] >= 0.):
#             raise ValueError("All given heat transfer coefficients must be non-negative.")
#         self._htcs = htcs[htcs[:, 0].argsort()]


#     @property
#     def period(self) -> float:

#         """
#         :return: The period of the chop settings in seconds.
#         """

#         return self._period
    

#     @period.setter
#     def period(self, period: float):

#         if period < 0:
#             raise ValueError("Period of chops must be non-negative.")
#         self._period = period


#     @property
#     def ambient_temperature(self) -> float:

#         """
#         :return: The ambient temperature for the simulation [K].
#         """

#         return self._ambient_temp
    

#     @ambient_temperature.setter
#     def ambient_temperature(self, temp: float):

#         if temp < 0:
#             raise ValueError("Ambient temperature must be non-negative.")
#         self._ambient_temp = temp

    
#     @property
#     def spatial_resolution(self) -> int:

#         """
#         :return: The number of spatial points in the finite difference grid.
#         """

#         return self._x_res
    

#     @spatial_resolution.setter
#     def spatial_resolution(self, points: int):

#         if points < 2:
#             raise ValueError("Number of spatial points must be at least 2.")
#         self._x_res = points
#         self._update_x_step() # Update x_step based on new spatial resolution


#     @property
#     def initial_temperatures(self) -> NDArray[np.float64]:

#         """
#         :return: The initial temperatures for the finite difference grid [K].
#         """

#         return self._init_temps
    

#     @initial_temperatures.setter
#     def initial_temperatures(self, initial_temps: NDArray[np.float64] | None):

#         if initial_temps is None:
#             self._init_temps: NDArray[np.float64] = np.full(self._x_res, self._ambient_temp) # Default to uniform ambient temperature
#             return
#         if len(initial_temps) != self._x_res:
#             raise ValueError("Length of initial temperatures array must match spatial resolution.")
#         self._init_temps = initial_temps


#     @property
#     def min_simulation_time(self) -> float:

#         """
#         :return: The minimum simulation time [s].
#         """

#         return self._min_time
    

#     @min_simulation_time.setter
#     def min_simulation_time(self, min_time: float):

#         if min_time < 0.0:
#             raise ValueError("Minimum simulation time must be non-negative.")
#         self._min_time = min_time
#         self._update_tick_count()


#     @property
#     def max_simulation_time(self) -> float:

#         """
#         :return: The maximum simulation time [s].
#         """

#         return self._max_time
    

#     @max_simulation_time.setter
#     def max_simulation_time(self, max_time: float):

#         if max_time <= 0.0:
#             raise ValueError("Maximum simulation time must be greater than 0.")
#         elif max_time <= self._min_time:
#             raise ValueError("Maximum simulation time must be greater than minimum simulation time.")
#         self._max_time = max_time
#         self._update_tick_count()


#     @property
#     def diffusion_number(self) -> float:

#         """
#         :return: The diffusion number (alpha * dt / dx^2) used for numerical stability.
#         """

#         return self._diff_num
    

#     @diffusion_number.setter
#     def diffusion_number(self, diff_num: float):

#         if diff_num <= 0 or diff_num > 0.5:
#             raise ValueError("Diffusion number must be greater than 0 and less than or equal to 0.5 for numerical stability.")
#         self._diff_num = diff_num
#         self._update_t_step() # Update t_step based on new diffusion number


#     @property
#     def max_t_step(self) -> float:

#         """
#         :return: The maximum time step [s] allowed by the simulation.
#         """

#         return self._max_t_step
    

#     @max_t_step.setter
#     def max_t_step(self, size: float):

#         if size <= 0.:
#             raise ValueError(f"The maximum step size allowed must be positive. Attempted: {size}.")
#         self._max_t_step = size
#         self._update_t_step()


#     ########################################
#     # Private Methods
#     ########################################


#     def _validate_init_temps(self, temps: NDArray[np.float64]): # Call this before running the simulation to catch if x_res was changed without updating initial temperatures

#         if len(temps) != self._x_res:
#             raise ValueError("Length of initial temperatures array must match spatial resolution.")
        

#     def _update_x_step(self):

#         if not hasattr(self, '_x_res'):
#             return # Allows initilization to complete before calculating x_step
#         self._x_step = self._system.length / (self._x_res - 1)
#         self._update_t_step() # Update t_step based on new x_step


#     def _update_t_step(self):

#         if not(hasattr(self, '_max_t_step')):
#             return
#         size = self._diff_num * (self._x_step ** 2) / self._system.diffusivity
#         if size < self._max_t_step:
#             self._t_step = size
#         else:
#             self._t_step = self._max_t_step
#             self._diff_num = self._system.diffusivity * self._max_t_step / (self._x_step**2)
#         self._update_tick_count()


#     def _update_tick_count(self):

#         if not hasattr(self, '_t_step'):
#             return
#         self._max_tick_count = int(self._max_time / self._t_step) + 1
#         self._min_tick_count = int(self._min_time / self._t_step) + 1
    

#     def _root_selector(self, roots_T: NDArray[np.complexfloating] | NDArray[np.floating]) -> float:

#         """
#         Select the appropriate root from the quartic equation based on physical constraints (real and positive).

#         :param NDArray[complex] roots_T: The array of roots from the quartic equation.
#         :return: The selected root that represents the boundary temperature [K].
#         """

#         real_roots = roots_T[abs(roots_T.imag) < 1e-10].real
#         positive_real_roots = real_roots[real_roots > 0]
#         if len(positive_real_roots) == 0:
#             raise ValueError("No valid positive real roots found for boundary temperature.")
#         if len(positive_real_roots) > 1:
#             raise ValueError("Multiple positive real roots found for boundary temperature, unable to select unique solution.")
#         return positive_real_roots[0] # Should only be one valid root based on physical constraints


#     def _solve_boundary_temp(self, epsilon: float, h: float, T_inside: float, T_gas: float) -> float:

#         """
#         Solve for the boundary temperature based on the heat transfer coefficients and emissivity.

#         :param float epsilon: The emissivity of the material at the boundary [dimensionless].
#         :param float h: The heat transfer coefficient at the boundary [W/m^2/K].
#         :param float T_inside: The temperature just inside the boundary [K].
#         :param float T_gas: The temperature of the gas adjacent to the boundary [K].
#         :return T_bound: The calculated boundary temperature [K].
#         """

#         k = self._system.conductivity
#         a4 = epsilon * BOLTZ * self._x_step
#         a1 = h * self._x_step + k
#         a0 = -k * T_inside - h * self._x_step * T_gas - a4 * (self._ambient_temp ** 4)
#         coeffs = [a4, 0., 0., a1, a0] # Coefficients for the quartic equation a4*T^4 + a1*T + a0 = 0
#         T_bound = self._root_selector(np.roots(coeffs))
#         return T_bound


#     def _iterate_internal_temps(self, T_new: NDArray[np.float64], temps: NDArray[np.float64]) -> NDArray[np.float64]:

#         """
#         Perform one iteration of the finite difference solver to update the internal temperatures based on the diffusion equation.

#         :param T_new: The array to store the new temperatures after the iteration.
#         :param temps: The current temperature array at all spatial points.

#         :return: A new temperature array with updated internal temperatures.
#         """

#         internal_t = temps[1:-1]
#         left = temps[:-2]
#         right = temps[2:]
#         cond_terms = self._diff_num * (right - 2 * internal_t + left)
#         T_new[1: -1] = internal_t + cond_terms
#         return T_new
    

#     def _print_update(self, temps: NDArray[np.float64], tick: int, sim_time: float, start_time: float, rms: float, saved: int, print_every: int):

#         if (print_every > 0) and (tick % print_every == 0):
#             runtime = perf_counter() - start_time
#             print(f"Tick {tick:,d}, T+{sim_time:.3f}[s], R+{runtime:.3f}[s], RMS: {rms:.3e}, Saved {saved:,d} snapshots.\n{temps}")


#     def _simulation_summary(self, tick: int, sim_time: float, start_time: float, saved: int, converged: bool):

#         """
#         Print a summary of the simulation results after completion.

#         :param tick: The number of ticks (iterations) taken to complete the simulation.
#         :param saved: The number of saved data points.
#         :param converged: Whether the simulation converged or reached maximum time without convergence.
#         """

#         runtime = perf_counter() - start_time
#         if converged:
#             print(f"Simulation converged in {tick} ticks or {sim_time:.3f}s with {saved} saved data points.\nSimulation took {runtime:.3f}s to run and averaged {tick/runtime:.3f} ticks/s.")
#         else:
#             print(f"Simulation reached maximum time without convergence with {saved} saved data points.\nSimulation took {runtime:.3f}s to run and averaged {tick/runtime:.3f} ticks/s.")


#     def _floor_interp(self, x_new: NDArray[np.float64], x: NDArray[np.float64], y: NDArray[np.float64], left: float | None = None) -> NDArray[np.float64]:

#         idx = np.searchsorted(x, x_new, side="right") - 1
#         if left is None:
#             idx = np.clip(idx, 0, len(y)-1)
#             return y[idx]
#         out = np.full(np.shape(x_new), left, dtype=np.float64)
#         mask = (idx >= 0.)
#         out[mask] = y[np.clip(idx[mask], 0, len(y)-1)]
#         return out


#     def _build_emis_lookup(self) -> NDArray[np.float64]:

#         emis_data = self._system.emissivities
#         emis_lookup = np.interp(np.arange(0, MAX_TEMP + 1, dtype=np.float64), emis_data[:, 0], emis_data[:, 1])
#         return emis_lookup
    

#     def _construct_metadata(self) -> dict[str, int | float | NDArray[np.float64]]:

#         metadata: dict[str, int | float | NDArray[np.float64]] = {
#             "dim": int(1),
#             "dx": self._x_step,
#             "dt": self._t_step,
#             "length": self._system.length,
#             "diff": self._system.diffusivity,
#             "cond": self._system.conductivity,
#             "temp_ambient": self._ambient_temp,
#             "emis": self._system.emissivities,
#             "htcs": self._htcs,
#             "gas_temps": self._gas_temps,
#             "init_temps": self._init_temps,
#             "period": self._period
#         }
#         return metadata
    

#     def _handle_snapshot_saving(
#             self,
#             file: DataHandler,
#             buffer: SnapshotBuffer,
#             new_temps: NDArray[np.float64],
#             time: float,
#             saved: int,
#             save_tol: float,
#             time_tol: float,
#             chunk_size: int,
#             flush: bool = False
#     ) -> int:
        
#         rms_last = np.sqrt(np.mean((new_temps - buffer.last_saved)**2))
#         if ((rms_last >= save_tol) and (time - buffer.last_saved_time >= time_tol)) or (time >= self._max_time):
#             buffer.times.append(time)
#             buffer.temps.append(new_temps)
#             buffer.last_saved = new_temps
#             buffer.last_saved_time = time
#             saved += 1
#             buffer.size += 1
#         if ((buffer.size != 0) and (buffer.size % chunk_size == 0)) or (time >= self._max_time) or flush:
#             file.append_snapshots(np.array(buffer.times), np.array(buffer.temps))
#             buffer.times.clear()
#             buffer.temps.clear()
#             buffer.size = 0
#         return saved


#     ########################################
#     # Public Methods
#     ########################################


#     def create_chop_schedule(self, array_map: NDArray[np.float64]) -> NDArray[np.float64]:

#         """
#         Given a 2D array of floats, returns a longer repeating version where the first column is increasing each repetition by 'period' until 'max_time' is reached.

#         :param array_map: The 2D array of floats mapping gas temperatures or heat transfer coefficients to simulation time.

#         :return: The lengthed periodic 2D array.
#         """

#         if len(array_map.shape) != 2:
#             raise ValueError(f"Inputted array must be 2D. Given array has shape {array_map.shape}.")
#         if any(array_map[:, 0] < 0.):
#             raise ValueError("All entries in the first column of the array must be non-negative.")
#         if len(np.unique(array_map[:, 0])) < len(array_map[:, 0]):
#             raise ValueError("All entries in the first column of the array must be unique.")
#         array_map = array_map[array_map[:, 0].argsort()]
#         if self._period <= array_map[-1, 0]:
#             raise ValueError(f"Period must be greater than the greatest entry in the first column, but {self._period} <= {array_map[-1, 0]}.")
#         if self._max_time <= self._period:
#             raise ValueError(f"The max time must be greater than the given period, but {self._max_time} <= {self._period}.")
        
#         n_repeats = int(np.floor(self._max_time / self._period))
#         blocks: list[NDArray[np.float64]] = []
#         i = 0
#         while i <= n_repeats:
#             block = array_map.copy()
#             block[:, 0] += i * self._period
#             blocks.append(block)
#             i += 1
#         result = np.vstack(blocks)
#         return result[result[:, 0] < self._max_time]


#     def run_simulation(
#             self,
#             filename: str,
#             save_evo: bool = True,
#             save_final: bool = False,
#             load_prev: bool = False,
#             conv_tol: float = 1e-3,
#             print_every: int = 100000,
#             save_tol: float = 1e-4,
#             time_tol: float = 1e-4,
#             chunk_size: int = 1000,
#             force_overwrite: bool = False,
#             max_runtime: float | None = None,
#     ):

#         """
#         Run the finite difference simulation for the given system and solver parameters.

#         :param filename: The filename to save the data to.
#         :param save_evo: Whether to save periodic snapshots of the temperature evolution over time to the file. Default is True.
#         :param save_final: Whether to save the final temperature distribution to the file. Default is False.
#         :param load_prev_final: Whether to load the previously saved final temperature distribution to use as this run's initial temperature distribution. Default is False.
#         :param conv_tol: The convergence tolerance of the simulation. The simulation will declare steady-state if the root mean square of the differences between iterations falls to or below this tolerance. Default is 1e-3.
#         :param print_every: The interval at which to print the simulation progress. Default is 100000. 0 means no printing.
#         :param save_tol: How large the RMS of differences between latest and last saved temperature distributions must be before it is saved. Default is 5e-3.
#         :param time_tol: How much time must pass between two distributions before another snapshot may be saved. Default is 1e-6s.
#         :param chunk_size: How many distributions to calculate before saving.
#         :param force_overwrite: Whether or not to force overwriting files for batch solving. Default is False.
#         :param max_runtime: If set, determines the maximum runtime allowed for the simulation before quitting. Default is None.
#         """

#         file = DataHandler(filename)
#         if load_prev:
#             file.load_data()
#             self._init_temps = file.init_temps
#         temps = self._init_temps
#         self._validate_init_temps(temps)

#         T_new = np.empty_like(temps)

#         file.initialize_storage((self._x_res,), self._construct_metadata(), force_overwrite)

#         cycle_ticks = int(round(self._period / self._t_step))
#         prev_cycle = np.empty((cycle_ticks, self._x_res), dtype=np.float64)
#         curr_cycle = np.empty((cycle_ticks, self._x_res), dtype=np.float64)
#         cycle_indx = cycles_completed = 0
#         post_cycles_rem = 2
#         buffer = SnapshotBuffer(times=[0.], temps=[temps.copy()], size=1, last_saved=temps.copy(), last_saved_time=0.)
#         saved = 1
#         rms = -1.
#         sim_time = rel_time = 0.

#         gas_temp0 = self._ambient_temp
#         gas_temp1 = self._ambient_temp
#         curr_gas_idx = -1
#         next_gas_idx = 0
#         gas_entries = self._gas_temps.shape[0]
#         next_gas_time = self._gas_temps[0, 0]

#         htc0 = self._htcs[0, 2]
#         htc1 = self._htcs[0, 2]
#         curr_htc_idx = -1
#         next_htc_idx = 0
#         htc_entries = self._htcs.shape[0]
#         next_htc_time = self._htcs[0, 0]

#         emis_lookup = self._build_emis_lookup()

#         converged = False
#         tick = 0
#         start_time = perf_counter()
#         while (
#             (post_cycles_rem > 0 or tick < self._min_tick_count)
#             and ((perf_counter() - start_time < max_runtime if max_runtime is not None else True) or tick < self._min_tick_count)
#             and (tick < self._max_tick_count)
#         ):

#             tick += 1
#             sim_time = tick * self._t_step
#             rel_time += self._t_step
#             if rel_time >= self._period:
#                 rel_time -= self._period

#                 curr_gas_idx = curr_htc_idx = -1
#                 next_gas_idx = next_htc_idx = 0
#                 next_gas_time = self._gas_temps[0, 0]
#                 next_htc_time = self._htcs[0, 0]

#             if (next_gas_idx != -1) and (rel_time >= next_gas_time):
#                 curr_gas_idx = next_gas_idx
#                 if next_gas_idx + 1 == gas_entries:
#                     next_gas_idx = -1
#                 else:
#                     next_gas_idx += 1
#                 gas_temp0 = self._gas_temps[curr_gas_idx, 1]
#                 gas_temp1 = self._gas_temps[curr_gas_idx, 2]
#                 next_gas_time = self._gas_temps[next_gas_idx, 0]

#             if (next_htc_idx != -1) and (rel_time >= next_htc_time):
#                 curr_htc_idx = next_htc_idx
#                 if next_htc_idx + 1 == htc_entries:
#                     next_htc_idx = -1
#                 else:
#                     next_htc_idx += 1
#                 htc0 = self._htcs[curr_htc_idx, 1]
#                 htc1 = self._htcs[curr_htc_idx, 2]
#                 next_htc_time = self._htcs[next_htc_idx, 0]

#             emis = emis_lookup[temps.astype(int)]
#             emis0 = emis[0]
#             emis1 = emis[-1]

#             T_new = temps.copy()
#             T_inside0 = temps[1]
#             T_inside1 = temps[-2]
#             T_new[0] = self._solve_boundary_temp(emis0, htc0, T_inside0, gas_temp0)
#             T_new[-1] = self._solve_boundary_temp(emis1, htc1, T_inside1, gas_temp1)
#             T_new = self._iterate_internal_temps(T_new, temps)
#             temps = T_new

#             curr_cycle[cycle_indx] = temps
#             cycle_indx += 1
#             if cycle_indx == cycle_ticks:
#                 cycle_indx = 0
#                 cycles_completed += 1
#                 if cycles_completed > 1:
#                     rms = np.sqrt(np.mean((curr_cycle - prev_cycle)**2))
#                     if (post_cycles_rem > 0) and (rms < conv_tol):
#                         post_cycles_rem -= 1
#                 curr_cycle, prev_cycle = prev_cycle, curr_cycle

#             rms_last_saved = np.sqrt(np.mean((temps - buffer.last_saved)**2))
#             if save_evo and (((rms_last_saved >= save_tol) and (sim_time - buffer.last_saved_time >= time_tol)) or (sim_time - buffer.last_saved_time >= 1e-4)):
#                 buffer.times.append(sim_time)
#                 buffer.last_saved_time = sim_time
#                 buffer.temps.append(temps)
#                 buffer.last_saved = temps
#                 saved += 1
#                 buffer.size += 1
#             if (buffer.size != 0) and (buffer.size - chunk_size == 0):
#                 file.append_snapshots(np.array(buffer.times), np.array(buffer.temps))
#                 buffer.times.clear()
#                 buffer.temps.clear()
#                 buffer.size = 0

#             self._print_update(temps, tick, sim_time, start_time, rms, saved, print_every)

#         # Loop done
#         buffer.times.append(sim_time)
#         buffer.temps.append(temps)
#         saved += 1
#         file.append_snapshots(np.array(buffer.times), np.array(buffer.temps))

#         self._final_temps = temps
#         if save_final:
#             file.init_temps = temps
#         file.close()
#         self._simulation_summary(tick, sim_time, start_time, saved, converged)


class FiniteDiffSolver1D:

    def __init__(
        self,
        therm_diff: float,
        therm_cond: float,
        emissivities: tuple[float, float],
        length: float,
        htc_kernel: NDArray[np.float64],
        gas_temps_kernel: NDArray[np.float64],
        chop_period: float,
        ambient_temps: tuple[float, float],
        initial_temp: float
    ):

        """
        :param therm_diff: The thermal diffusivity of the material in m^2/s.
        :param therm_cond: The thermal conductivity of the material in W/m/K
        :param emissivites: A tuple of the left- and right-side emissivities of the material.
        :param length: The length of the sample in meters.
        :param htc_kernel: A 2D, three column array where the first column represents time and the second and third columns represent the heat transfer coefficients in W/m^2/K of the left and right sides at that time.
        :param gas_temps_kernel: A 2D, three column array where the first column represents time and the second and third columns represent the temperatures in Kelvin of the environment immediately beyond the left and right sides at that time.
        :param chop_period: The period of the chopper motion.
        :param ambient_temps: A tuple of the left- and right-side ambient temperatures in Kelvin.
        :param initial_temp: The initial temperature of the sample in Kelvin.
        """

        self.thermal_diffusivity = therm_diff
        self.thermal_conductivity = therm_cond
        self.emissivities = emissivities
        self.length = length
        self.htc_kernel = htc_kernel
        self.gas_temps_kernel = gas_temps_kernel
        self.chop_period = chop_period
        self.ambient_temps = ambient_temps
        self.initial_temp = initial_temp


    ####################
    # Getters and setters
    ####################


    @property
    def thermal_diffusivity(self) -> float:

        """
        The thermal diffusivity of the material in m^2/s.
        """

        return self._diff
    

    @thermal_diffusivity.setter
    def thermal_diffusivity(self, therm_diff: float):

        if not isinstance(therm_diff, float):
            raise TypeError("Parameter 'therm_diff' must be of type float.")
        if therm_diff <= 0:
            raise ValueError("Parameter 'therm_diff' must be a positive number.")
        self._diff = therm_diff


    @property
    def thermal_conductivity(self) -> float:

        """
        The thermal conductivity of the material in W/m/K.
        """

        return self._cond


    @thermal_conductivity.setter
    def thermal_conductivity(self, therm_cond: float):

        if not isinstance(therm_cond, float):
            raise TypeError("Parameter 'therm_cond' must be of type float.")
        if therm_cond <= 0:
            raise ValueError("Parameter 'therm_cond' must be positive number.")
        self._cond = therm_cond


    @property
    def emissivities(self) -> tuple[float, float]:

        """
        The emissivities of the left- and right-sides of the material.
        """

        return self._emis


    @emissivities.setter
    def emissivities(self, emis: tuple[float, float]):

        if len(emis) != 2:
            raise ValueError(f"Parameter 'emissivities' must be a tuple of length 2. Tried length {len(emis)}.")
        if not (isinstance(emis[0], float) and isinstance(emis[1], float)):
            raise ValueError(f"Parameter 'emissivities' must only include floats. Contains types {type(emis[0])} and {type(emis[1])}.")
        for emis_val in emis:
            if (emis_val < 0) or (emis_val > 1):
                raise ValueError(f"Parameter 'emissivities' may only contain values between 0 and 1 inclusive. Contains value {emis_val}.")
        self._emis = emis


    @property
    def length(self) -> float:

        """
        The length of the sample in meters.
        """

        return self._length


    @length.setter
    def length(self, l: float):

        if not isinstance(l, float):
            raise TypeError("Parameter 'length' must be of type float.")
        if l <= 0:
            raise ValueError(f"Parameter 'length' must be a positive number. Passed {l}.")
        self._length = l


    @property
    def htc_kernel(self) -> NDArray[np.float64]:

        """
        A 2D, three column array where the first column represents time and the second and third columns represent the heat transfer coefficients in W/m^2/K of the left and right sides at that time.
        """

        return self._htcs


    @htc_kernel.setter
    def htc_kernel(self, kernel: NDArray[np.float64]):

        if not isinstance(kernel, np.ndarray):
            raise TypeError("Parameter 'htc_kernel' must be of type np.ndarray.")
        if kernel.ndim != 2:
            raise ValueError(f"Parameter 'htc_kernel' must be a 2D array. Passed shape {kernel.shape}.")
        if kernel.shape[1] != 3:
            raise ValueError(f"Parameter 'htc_kernel' must contain three columns. Passed shape {kernel.shape}.")
        kernel = kernel[kernel[:, 0].argsort()]
        if np.min(kernel) < 0:
            raise ValueError(f"Parameter 'htc_kernel' may only contain non-negative values. Tried value {np.min(kernel)} in position {np.argmin(kernel)}.")
        if kernel[:, 0].size != np.unique(kernel[:, 0]).size:
            raise ValueError(f"Parameter 'htc_kernel' may only contain unique values in its first column. Passed {kernel[:, 0]}.")
        self._htcs = kernel


    @property
    def gas_temps_kernel(self) -> NDArray[np.float64]:

        """
        A 2D, three column array where the first column represents time and the second and third columns represent the temperatures in Kelvin of the environment immediately beyond the left and right sides at that time.
        """

        return self._gas_kernel


    @gas_temps_kernel.setter
    def gas_temps_kernel(self, kernel: NDArray[np.float64]):

        if not isinstance(kernel, np.ndarray):
            raise TypeError("Parameter 'gas_temps_kernel' must be of type np.ndarray.")
        if kernel.ndim != 2:
            raise ValueError(f"Parameter 'gas_temps_kernel' must be a 2D array. Passed shape {kernel.shape}.")
        if kernel.shape[1] != 3:
            raise ValueError(f"Parameter 'gas_temps_kernel' must contain three columns. Passed shape {kernel.shape}.")
        kernel = kernel[kernel[:, 0].argsort()]
        if np.min(kernel) < 0:
            raise ValueError(f"Parameter 'gas_temps_kernel' may only contain non-negative values. Tried value {np.min(kernel)} in position {np.argmin(kernel)}.")
        if kernel[:, 0].size != np.unique(kernel[:, 0]).size:
            raise ValueError(f"Parameter 'gas_temps_kernel' may only contain unique values in its first column. Passed {kernel[:, 0]}.")
        self._gas_kernel = kernel


    @property
    def chop_period(self) -> float:

        """
        The period of the chopper motion.
        """

        return self._period


    @chop_period.setter
    def chop_period(self, period: float):

        if not isinstance(period, float):
            raise TypeError("Parameter 'chop_period' must be of type float.")
        if (period != 0.) and (period <= np.max(self._htcs[:, 0])):
            raise ValueError(f"Parameter 'chop_period' must be 0. or greater than the greatest value in the first column of parameter 'htc_kernel'. Passed {period} <= {np.max(self._htcs[:, 0])}.")
        if (period != 0.) and (period <= np.max(self._gas_kernel[:, 0])):
            raise ValueError(f"Parameter 'chop_period' must be 0. or greater than the greatest value in the first column of parameter 'gas_temps_kernel'. Passed {period} <= {np.max(self._gas_kernel[:, 0])}.")
        self._period = period


    @property
    def ambient_temps(self) -> tuple[float, float]:

        """
        A tuple of the left- and right-side ambient temperatures in Kelvin.
        """

        return self._ambient_temps


    @ambient_temps.setter
    def ambient_temps(self, temps: tuple[float, float]):

        if len(temps) != 2:
            raise ValueError(f"Parameter 'ambient_temps' must be a tuple of length 2. Tried length {len(temps)}.")
        if not (isinstance(temps[0], float) and isinstance(temps[1], float)):
            raise ValueError(f"Parameter 'ambient_temps' must only include floats. Contains types {type(temps[0])} and {type(temps[1])}.")
        for temps_val in temps:
            if temps_val < 0:
                raise ValueError(f"Parameter 'ambient_temps' may only contain non-negative values. Contains value {temps_val}.")
        self._ambient_temps = temps


    @property
    def initial_temp(self) -> float:

        """
        The initial temperature of the sample in Kelvin.
        """

        return self._init_temp


    @initial_temp.setter
    def initial_temp(self, temp: float):

        if not isinstance(temp, float):
            raise TypeError("Parameter 'initial_temp' must be of type float.")
        if temp < 0:
            raise ValueError(f"Parameter 'initial_temp' must be a non-negative number. Passed {temp}.")
        self._init_temp = temp


    ####################
    # Private Methods
    ####################


    def _validate_sim_inputs(
            self,
            x_points: int,
            tstep: float,
            save_every_n_steps: int,
            min_sim_time: float,
            max_runtime: float,
            print_update_every: float,
            conv_tol: float,
            chunk_size: int
    ):

        if not isinstance(x_points, int):
            raise TypeError(f"Argument 'x_points' must be of type int. Passed type {type(x_points)}.")
        if x_points < 10:
            raise ValueError(f"Argument 'x_points' must be at least 10. Passed {x_points}.")

        if not isinstance(tstep, float):
            raise TypeError(f"Argument 'tstep' must be of type float. Passed type {type(tstep)}.")
        if tstep <= 0:
            raise ValueError(f"Argument 'tstep' must be greater than 0. Passed {tstep}.")
        period_steps_float = self._period / tstep
        period_ticks = int(round(period_steps_float))
        if not np.isclose(period_steps_float, period_ticks, rtol=0.):
            raise ValueError("The quotient of the heating cycle period and the argument 'tstep' must be a whole number.")

        if not isinstance(save_every_n_steps, int):
            raise TypeError(f"Argument 'save_every_n_steps' must be of type int. Passed type {type(x_points)}.")
        if x_points < 1:
            raise ValueError(f"Argument 'save_every_n_steps' must be at least 1. Passed {x_points}.")

        if not isinstance(min_sim_time, float):
            raise TypeError(f"Argument 'min_sim_time' must be of type float. Passed type {type(min_sim_time)}.")
        if min_sim_time < 0:
            raise ValueError(f"Argument 'min_sim_time' must be greater than or equal to 0. Passed {min_sim_time}.")

        if not isinstance(max_runtime, float):
            raise TypeError(f"Argument 'max_runtime' must be of type float. Passed type {type(max_runtime)}.")
        if max_runtime < 0:
            raise ValueError(f"Argument 'max_runtime' must be greater than or equal to 0. Passed {max_runtime}.")

        if not isinstance(print_update_every, float):
            raise TypeError(f"Argument 'print_update_every' must be of type float. Passed type {type(print_update_every)}.")
        if print_update_every < 0:
            raise ValueError(f"Argument 'print_update_every' must be greater than or equal to 0. Passed {print_update_every}.")

        if not isinstance(conv_tol, float):
            raise TypeError(f"Argument 'conv_tol' must be of type float. Passed type {type(conv_tol)}.")
        if conv_tol <= 0:
            raise ValueError(f"Argument 'conv_tol' must be greater than 0. Passed {conv_tol}.")

        if not isinstance(chunk_size, int):
            raise TypeError(f"Argument 'chunk_size' must be of type int. Passed type {type(chunk_size)}.")
        if chunk_size <= 0:
            raise ValueError(f"Argument 'chunk_size' must be greater than 0. Passed {chunk_size}.")


    def _construct_coef_matrix(self, x_points: int, diff_num: float) -> NDArray[np.float64]:

        coef_matrix = np.zeros((x_points, x_points), dtype=np.float64)

        coef_matrix[0, 0] = 3 + 4*diff_num
        coef_matrix[-1, -1] = 3 + 4*diff_num
        coef_matrix[0, 1] = 1 - 4*diff_num
        coef_matrix[-1, -2] = 1 - 4*diff_num

        for i in range(1, x_points-1):
            coef_matrix[i, i-1] = -diff_num
            coef_matrix[i, i] = 2*(1 + diff_num)
            coef_matrix[i, i+1] = -diff_num

        return coef_matrix


    def _construct_map(self, kernel: NDArray[np.float64], period: float, tstep: float) -> tuple[NDArray[np.float64], int]:

        if period == 0.:
            _period = kernel[-1, 0]
            period = tstep * (np.ceil(_period / tstep) + 1) # Does not globally redefine period. Just used here as "time value that encompasses the kernel"
        steps = int(round(period / tstep))
        indices = np.ceil(kernel[:, 0] / tstep).astype(int)
        counts = np.diff(np.append(indices, steps))
        value_map = np.column_stack((
            np.arange(steps, dtype=np.float64) * tstep,
            np.repeat(kernel[:, 1:], counts, axis=0),
        ))
        return value_map, steps


    def _get_vals_from_map(self, value_map: NDArray[np.float64], tick: int, map_ticks: int) -> NDArray[np.float64]:

        if tick >= map_ticks:
            return value_map[-1, 1:]
        return value_map[tick, 1:]


    def _construct_b_vector(
            self,
            curr_temps: NDArray[np.float64],
            diff_num: float,
            nonlinear_coef: float,
            htcs: NDArray[np.float64],
            gasses: NDArray[np.float64],
            emisses: tuple[float, float],
            ambients: tuple[float, float],
            b_vec: NDArray[np.float64]
    ) -> NDArray[np.float64]:

        left_int = curr_temps[:-2]
        mid_int = curr_temps[1:-1]
        right_int = curr_temps[2:]
        b_vec[1:-1] = diff_num*left_int + 2*(1-diff_num)*mid_int + diff_num*right_int

        left_flux: float = htcs[0]*(curr_temps[0] - gasses[0]) + emisses[0]*BOLTZ*(curr_temps[0]**4 - ambients[0]**4)
        right_flux: float = -htcs[1]*(curr_temps[-1] - gasses[1]) - emisses[1]*BOLTZ*(curr_temps[-1]**4 - ambients[1]**4)

        b_vec[0] = (3 - 4*diff_num)*curr_temps[0] + (1 + 4*diff_num)*curr_temps[1] - 4*nonlinear_coef*left_flux
        b_vec[-1] = (1 + 4*diff_num)*curr_temps[-2] + (3 - 4*diff_num)*curr_temps[-1] + 4*nonlinear_coef*right_flux
        return b_vec


    def _find_boundary_fluxes(
            self,
            left_temp: float,
            right_temp: float,
            htcs: NDArray[np.float64],
            gasses: NDArray[np.float64],
            emisses: tuple[float, float],
            ambients: tuple[float, float]
    ) -> tuple[float, float, float, float]:

        left_flux: float = htcs[0]*(left_temp - gasses[0]) + emisses[0]*BOLTZ*(left_temp**4 - ambients[0]**4)
        right_flux: float = -htcs[1]*(right_temp - gasses[1]) - emisses[1]*BOLTZ*(right_temp**4 - ambients[1]**4)
        left_deriv: float = htcs[0] + 4*emisses[0]*BOLTZ*left_temp**3
        right_deriv: float = -htcs[1] - 4*emisses[1]*BOLTZ*right_temp**3
        return left_flux, right_flux, left_deriv, right_deriv


    def _solve_newton(
            self,
            old_temps: NDArray[np.float64],
            x_points: int,
            coef_matrix: NDArray[np.float64],
            b_vector: NDArray[np.float64],
            nonlinear_coef: float,
            htcs: NDArray[np.float64],
            gasses: NDArray[np.float64],
            emisses: tuple[float, float],
            ambients: tuple[float, float],
            newton_tol: float,
            max_iter: int
    ) -> NDArray[np.float64]:

        guess = old_temps.copy()
        iteration = 0
        residual_norm = np.inf
        while iteration < max_iter:
            iteration += 1

            left_flux, right_flux, left_deriv, right_deriv = self._find_boundary_fluxes(
                guess[0],
                guess[-1],
                htcs,
                gasses,
                emisses,
                ambients
            )
            
            residual = coef_matrix@guess - b_vector
            residual[0] += 4*nonlinear_coef*left_flux
            residual[-1] -= 4*nonlinear_coef*right_flux # Double-negative is intended

            residual_norm = np.linalg.norm(residual, ord=np.inf)
            residual_scale = max(1., np.linalg.norm(b_vector, ord=np.inf))

            if residual_norm <= newton_tol*residual_scale:
                return guess

            jacobian = coef_matrix.copy()
            jacobian[0, 0] += 4*nonlinear_coef*left_deriv
            jacobian[-1, -1] -= 4*nonlinear_coef*right_deriv

            banded_jacobian = np.zeros((3, x_points), dtype=np.float64)
            banded_jacobian[0, 1:] = np.diag(jacobian, k=1)
            banded_jacobian[1, :] = np.diag(jacobian)
            banded_jacobian[2, :-1] = np.diag(jacobian, k=-1)

            correction = solve_banded((1, 1), banded_jacobian, -residual)
            guess += correction

        raise RuntimeError(
            f"Newton-Raphson failed to converge after {max_iter} iterations.\n\
            Final residual: {residual_norm:.3e}"
        )


    def _construct_metadata(self, xstep: float, tstep: float) -> dict[str, float | tuple[float, float] | NDArray[np.float64]]:

        metadata: dict[str, float | tuple[float, float] | NDArray[np.float64]] = {
            "dim": int(1),
            "dx": xstep,
            "dt": tstep,
            "length": self._length,
            "diff": self._diff,
            "cond": self._cond,
            "init_temp": self._init_temp,
            "emis": self._emis,
            "htcs": self._htcs,
            "gas_temps": self._gas_kernel,
            "ambient_temps": self._ambient_temps,
            "period": self._period
        }
        return metadata


    def _print_update(self, sim_time: float, temps: NDArray[np.float64], runtime: float, roc: float, tick: int):

        print(f"Tick {tick:,.0f}: T+{sim_time:.3f}s, R+{runtime:.3f}s, RoC={roc:.5g}K/s, Averaging {tick/runtime:.3f}ticks/s\n\
        {temps}")


    def _print_summary(self, converged: bool, conv_tol: float, runtime: float, tick: int, final_temps: NDArray[np.float64]):

        if converged:
            print(f"Simulation converged to RoC<={conv_tol:.5e}K/s in {runtime:.3f}s and {tick:,.0f} ticks.")
            print(f"Averaged {tick/runtime:.3f}ticks/s.")
            print(f"Final Temperature Distribution [K]:\n{final_temps}")


    ####################
    # Public Methods
    ####################


    def run_solver(
        self,
        save_to: str,
        x_points: int = 25,
        tstep: float = 2**-14,
        save_every_n_ticks: int = 16,
        min_sim_time: float = 10.,
        max_runtime: float = 600.,
        print_update_every: float = 60.,
        conv_tol: float = 0.01,
        chunk_size: int = 1000,
        newton_tol: float = 1e-10,
        max_newton_iter: int = 20
    ):

        """
        Numerically solves the transient heat PDE for the described system.

        :param save_to: The .hdf5 file to save the data to.
        :param x_points: The number of spatial points to use in the simulation. Defaults to 25. Must be at least 10.
        :param tstep: The size of the time step to use in the simulation in seconds. Recommended to keep this binary to avoid floating point roundoff issues. Default is 2e-14.
        :param save_every_n_ticks: How often to save data to the file. Higher numbers means fewer data points are saved, saving on file size. Default is 16.
        :param min_sim_time: The minimum amount of simulation time in seconds the solver may run for before it may stop. Default is 10s.
        :param max_runtime: The maximum amount of real time in seconds the solver may run for before it must stop. Default is 600s. Must be greater than 'min_sim_time'.
        :param print_update_every: The amount of real time in seconds that must pass before the solver prints an update on its progress. Default is 60s.
        :param conv_tol: The maximum value the average magnitude of the change in temperatures per second may take in K/s before the system declares convergence. Default is 0.01K/s.
        :param chunk_size: How many data points to write to the file at a time. Smaller values slow the solver down while larger numbers take more memory. Default is 1000.
        :param newton_conv: The convergence tolerance of the solver when finding the temperature distribution at the next time step. Default is 1e-10.
        :param max_newton_iter: The maximum number of iterations the newton solver may attempt before declaring a runtime error. Default is 20.
        """

        self._validate_sim_inputs(x_points, tstep, save_every_n_ticks, min_sim_time, max_runtime, print_update_every, conv_tol, chunk_size)
        file = DataHandler(save_to)

        xstep = self._length / (x_points - 1)
        diff_num = self._diff * tstep / (xstep**2)
        nonlinear_coef = self._diff * tstep / (self._cond * xstep)
        coef_matrix = self._construct_coef_matrix(x_points, diff_num)

        period = self._period
        period_ticks = int(period / tstep)

        emisses = self._emis
        ambients = self._ambient_temps
        htc_map, htc_map_ticks = self._construct_map(self._htcs, period, tstep)
        gas_map, gas_map_ticks = self._construct_map(self._gas_kernel, period, tstep)

        old_htcs = self._get_vals_from_map(htc_map, 0, htc_map_ticks)
        old_gasses = self._get_vals_from_map(gas_map, 0, gas_map_ticks)
        old_temps = np.full(x_points, self._init_temp, dtype=np.float64)
        new_temps = np.empty_like(old_temps)
        b_vector = np.copy(old_temps)

        starttime = update_realtime = perf_counter()
        old_sim_time = runtime = 0.
        tick = cycle_tick = ticks_since_save = 0

        file.initialize_storage((x_points,), self._construct_metadata(xstep, tstep))

        buffer = SnapshotBuffer(
            times = [0.],
            temps = [old_temps.copy()],
            space_left = chunk_size - 1
        )

        prev_cycle = old_temps.copy()
        roc = conv_tol + 1
        roc_factor = 1/tstep if (period == 0.) else 1/period

        converged = False
        sim_ended = ((roc < conv_tol) and (old_sim_time >= min_sim_time)) or (runtime > max_runtime)
        while not sim_ended:
            tick += 1
            ticks_since_save += 1
            new_sim_time = tick * tstep

            cycle_tick += 1
            if (period_ticks > 0) and (cycle_tick >= period_ticks):
                cycle_tick -= period_ticks
            new_htcs = self._get_vals_from_map(htc_map, cycle_tick, htc_map_ticks)
            new_gasses = self._get_vals_from_map(gas_map, cycle_tick, gas_map_ticks)

            b_vector = self._construct_b_vector(
                old_temps,
                diff_num,
                nonlinear_coef,
                old_htcs,
                old_gasses,
                emisses,
                ambients,
                b_vector
            )
            
            new_temps = self._solve_newton(
                old_temps,
                x_points,
                coef_matrix,
                b_vector,
                nonlinear_coef,
                new_htcs,
                new_gasses,
                emisses,
                ambients,
                newton_tol,
                max_newton_iter
            )

            if period_ticks == 0:
                roc: float = np.sqrt(np.mean((new_temps - old_temps)**2))*roc_factor # Average absolute change in node temp. per second
            elif cycle_tick == 0:
                roc: float = np.sqrt(np.mean((new_temps - prev_cycle)**2))*roc_factor
                prev_cycle = new_temps.copy()

            runtime = perf_counter() - starttime
            if perf_counter() - update_realtime >= print_update_every:
                update_realtime = perf_counter()
                self._print_update(new_sim_time, new_temps, runtime, roc, tick)

            converged = (roc < conv_tol)
            sim_ended = ((roc < conv_tol) and (old_sim_time >= min_sim_time)) or (runtime > max_runtime)

            if sim_ended or (ticks_since_save >= save_every_n_ticks):
                ticks_since_save = 0
                buffer.times.append(new_sim_time)
                buffer.temps.append(new_temps.copy())
                buffer.space_left -= 1

            if buffer.space_left <= 0:
                file.append_snapshots(
                    np.array(buffer.times),
                    np.array(buffer.temps)
                )
                buffer.times.clear()
                buffer.temps.clear()
                buffer.space_left = chunk_size

            old_sim_time = new_sim_time
            old_temps = new_temps
            old_htcs = new_htcs
            old_gasses = new_gasses

        if buffer.space_left < chunk_size:
            file.append_snapshots(
                np.array(buffer.times),
                np.array(buffer.temps)
            )
        file.close()
        self._print_summary(converged, conv_tol, runtime, tick, new_temps)