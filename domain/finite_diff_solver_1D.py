# ###################
# Ian Janes
# Prof. Don Lipkin
# Finite Difference Solver class file
# ###################

import numpy as np
from domain.domain_constants import *
from numpy.typing import NDArray
from scipy.linalg import solve_banded
from services.data_handling import DataHandler
from services.snapshot_buffer_dataclass import SnapshotBuffer
from time import perf_counter

np.set_printoptions(linewidth=200, threshold=10, formatter={"float": lambda x: f"{x:8.3f}"})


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
            conv_buffer: float,
            chunk_size: int,
            newton_tol: float,
            max_newton_iter: int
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
        if save_every_n_steps < 1:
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

        if not isinstance(conv_buffer, float):
            raise TypeError(f"Argument 'conv_buffer' must be of type float. Passed type {type(conv_buffer)}.")
        if conv_buffer < 0:
            raise ValueError(f"Argument 'conv_buffer' must be non-negative. Passed {conv_buffer}.")

        if not isinstance(chunk_size, int):
            raise TypeError(f"Argument 'chunk_size' must be of type int. Passed type {type(chunk_size)}.")
        if chunk_size <= 0:
            raise ValueError(f"Argument 'chunk_size' must be greater than 0. Passed {chunk_size}.")

        if not isinstance(newton_tol, float):
            raise TypeError(f"Argument 'newton_tol' must be of type float. Passed type {type(newton_tol)}.")
        if newton_tol <= 0:
            raise ValueError(f"Argument 'newton_tol' must be greater than 0. Passed {newton_tol}.")

        if not isinstance(max_newton_iter, int):
            raise TypeError(f"Argument 'max_newton_iter' must be of type int. Passed type {type(x_points)}.")
        if max_newton_iter < 1:
            raise ValueError(f"Argument 'max_newton_iter' must be at least 1. Passed {x_points}.")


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


    def _construct_metadata(self, xstep: float, tstep: float, conv_tol: float, conv_buffer: float) -> dict[str, float | tuple[float, float] | NDArray[np.float64]]:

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
            "period": self._period,
            "conv_tol": conv_tol,
            "conv_buffer": conv_buffer
        }
        return metadata


    def _print_update(self, sim_time: float, temps: NDArray[np.float64], runtime: float, roc: float, tick: int):

        print(f"Tick {tick:,.0f}: T+{sim_time:.3f}s, R+{runtime:.3f}s, RoC={roc:.5g}K/s, Averaging {tick/runtime:.3f}ticks/s\n\
        {temps}")


    def _print_summary(
            self,
            converged: bool,
            roc: float,
            runtime: float,
            tick: int,
            final_temps: NDArray[np.float64],
            conv_tick: int,
            conv_time: float,
            was_cut_short: bool
    ):

        if converged:
            print(f"Simulation converged to RoC<={roc:.5e}K/s in {runtime:.3f}s and {tick:,.0f} ticks.")
            print(f"Converged at tick {conv_tick:,.0f}: T+{conv_time:.3f}s") # RE-ADD ROUNDING
            print(f"Averaged {tick/runtime:.3f}ticks/s.")
            print(f"Final Temperature Distribution [K]:\n{final_temps}")
            if was_cut_short:
                print(f"Inspection of data is necessary. Simulation reached maximum runtime before the convergence buffer was seen through.")
        else:
            print(f"Simulation failed to converge in {runtime:.3f}s and {tick:,.0f} ticks.")
            print(f"Achieved RoC<={roc:.5e}K/s. Averaged {tick/runtime:.3f}ticks/s.")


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
        conv_buffer: float = 0.,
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
        :param conv_buffer: The minimum amount of simulation time in seconds after convergence to keep running. Default is 0s.
        :param chunk_size: How many data points to write to the file at a time. Smaller values slow the solver down while larger numbers take more memory. Default is 1000.
        :param newton_conv: The convergence tolerance of the solver when finding the temperature distribution at the next time step. Default is 1e-10.
        :param max_newton_iter: The maximum number of iterations the newton solver may attempt before declaring a runtime error. Default is 20.
        """

        self._validate_sim_inputs(
            x_points,
            tstep,
            save_every_n_ticks,
            min_sim_time,
            max_runtime,
            print_update_every,
            conv_tol,
            conv_buffer,
            chunk_size,
            newton_tol,
            max_newton_iter
        )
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
        new_sim_time = old_sim_time = runtime = 0.
        tick = cycle_tick = ticks_since_save = 0

        file.initialize_storage((x_points,), self._construct_metadata(xstep, tstep, conv_tol, conv_buffer))

        saved = 1
        buffer = SnapshotBuffer(
            times = [0.],
            temps = [old_temps.copy()],
            space_left = chunk_size - 1
        )

        prev_cycle = old_temps.copy()
        roc = conv_tol + 1
        roc_factor = 1/tstep if (period == 0.) else 1/period

        converged = False
        conv_tick = -1
        conv_time = -1.

        end_time = np.inf
        sim_ended = False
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
            if converged and (end_time == np.inf):
                conv_tick = saved
                conv_time = new_sim_time
                end_time = old_sim_time + conv_buffer

            sim_ended = ((old_sim_time >= end_time) and (old_sim_time >= min_sim_time)) or (runtime > max_runtime)
            if sim_ended or (ticks_since_save >= save_every_n_ticks):
                buffer.times.append(new_sim_time)
                buffer.temps.append(new_temps.copy())
                ticks_since_save = 0
                saved += 1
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
        file.store_conv_tick(conv_tick)
        file.close()

        was_cut_short = (conv_time + conv_buffer >= new_sim_time)
        self._print_summary(
            converged,
            roc,
            runtime,
            tick,
            new_temps,
            conv_tick,
            conv_time, 
            was_cut_short
        )