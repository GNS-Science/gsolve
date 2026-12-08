# GSolve - gravity processing software.
# Copyright (c) 2026 Earth Sciences New Zealand.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPLv3

# Copyright (c) 2025 Earth Sciences New Zealand.

import importlib.metadata
import pathlib
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import field_validator, model_validator

from gsolve.core._typing import FilePath, GSolveSolverReturn, SolverMethod
from gsolve.core.data import GSolveParameters
from gsolve.core.utils import is_list_like, to_naive_utc_datetime

__all__ = ["GSolveResults", "GSolveSolutionParameters"]

type _PlotGravityUnit = Literal["uGal", "mGal", "mgal", "ugal"]

_MIN_OBS_FOR_R_SQUARED = 3


def _linear_drift_r_squared(obs: pd.DataFrame, drift: float) -> float:
    """Coefficient of determination of a linear drift fit.

    The drift signal is ``y = residual + drift * timedelta`` (as plotted by
    ``GSolveResults.plot_residual_drift``) and ``R² = 1 - SS_res / SS_tot``
    with ``SS_res = sum(residual**2)`` and ``SS_tot = sum((y - mean(y))**2)``.

    Returns NaN when there are fewer than three observations or ``y`` has no
    variation, as R² is not meaningful in those cases.
    """
    if len(obs) < _MIN_OBS_FOR_R_SQUARED:
        return np.nan
    residual = obs["residual"].to_numpy(dtype=float)
    y = residual + drift * obs["timedelta"].to_numpy(dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if np.isclose(ss_tot, 0.0):
        return np.nan
    return 1.0 - float(np.sum(residual**2)) / ss_tot


class GSolveSolutionParameters(GSolveParameters):
    """Class to store input parameters and solution metadata for a Gsolve solution.

    This class is generated internally and returned as ``GsolveResults.params``
    attribute.  You probably do not need to create this class directly.

    Attributes
    ----------
    method : SolverMethod | {1, 2, 3}
        The gsolve solver method used (a ``SolverMethod`` member).
    use_loops: bool
        If loops were used in the solution.
    percentile_clipping: float
        The percentile clip applied.
    solve_for_calibration_factor : bool, default False
        If solution solved for gravity meter calibration factor.
    calculated_calibration_factor : float, default NaN
        The output calibration factor if ``calculate_calibration_factor`` is True.
    gsolve_run_datetime : pandas.Timestamp, optional
        The solution runtime.  If not defined, will be set automatically at
        object initialization.
    gsolve_version : str, optional
        If unset, attempt to set by calling ``importlib.metadata.version()``.

    """

    method: SolverMethod
    use_loops: bool
    percentile_clipping: float
    calculate_calibration_factor: bool
    calculated_calibration_factor: float = np.nan
    gsolve_run_datetime: pd.Timestamp | None = None
    gsolve_version: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _apply_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        run_dt = data.get("gsolve_run_datetime")
        if run_dt is None:
            run_dt = pd.Timestamp.now("UTC")
        data["gsolve_run_datetime"] = to_naive_utc_datetime(run_dt, allow_nat=False)

        if data.get("gsolve_version") is None:
            try:
                data["gsolve_version"] = importlib.metadata.version("gsolve")
            except importlib.metadata.PackageNotFoundError:
                data["gsolve_version"] = "unknown"

        return data

    @field_validator("method", mode="before")
    @classmethod
    def _coerce_method(cls, value: SolverMethod | float | str) -> SolverMethod:
        """Normalise ``method`` on every ingestion path via ``from_value``.

        This applies to direct construction and to ``from_series`` /
        ``from_excel`` alike, so an ``int``, an integral ``float`` (including
        numpy scalars), a numeric string such as ``"2"``, or a member name are
        all accepted and stored as a :class:`SolverMethod` member.
        """
        return SolverMethod.from_value(value)

    def to_dict(self) -> dict:
        """Return parameters as a dict, with ``method`` as a plain ``int``.

        The ``method`` field is a :class:`SolverMethod` member. It is
        coerced to its integer value here so serialized forms (Series, Excel)
        store a bare integer rather than the enum object.
        """
        data = super().to_dict()
        data["method"] = SolverMethod.to_int(self.method)
        return data


class GSolveResults:
    """Class to store the results from a gsolve network adjustment.

    This class is returned by ``gsolve_algorithms.gsolve_lstsq()``.  It is not intended
    to be created directly.

    Parameters
    ----------
    method : SolverMethod | {1, 2, 3}
        The gsolve solver method used (a ``SolverMethod`` member).
    use_loops: bool
        If loops were used in the solution.
    calculate_calibration_factor : bool
        If solution solved for gravity meter calibration factor.
    percentile_clipping: float
        The percentile clip applied.

    Attributes
    ----------
    params : GSolveSolutionParameters
        An object containing the gsolve solution input parameters, runtime metadata, and
        calculated instrument calibration factor (if applicable).
    obs_solution : DataFrame
        The observation residuals following network adjustment. Observations where the
        'active' field is False were excluded from the solution after 'percentile_clipping'.
    loop_solution : DataFrame
        The drift rate and baseline solution for each loop. Columns 'drift' and 'baseline'
        are the coefficients of a linear equation to compute gravity adjustments
        as a function of time a given loop: . The adjustment is given by:

        .. math:: g_{adj}(t) = g_{drift} t + g_{baseline}

        where :math:`t` is time since the start of the  (``timedelta`` column in
        obj.obs_solution attribute), :math:`g_{drift}` is the drift rate and :math:`g_{baseline}`
        is a constant taken from the ``drift`` and ``baseline`` columns of loop_solution.
        Finally, the absolute gravity for some observed gravity :math:`g_{obs}` at
        time :math:`t` is given by:

        .. math:: g_{abs} = g_{obs} + g_{adj}

        Column 'r_squared' is the coefficient of determination of the drift line,
        computed from active observations as :math:`1 - SS_{res} / SS_{tot}`, where
        the drift signal is ``residual + drift * timedelta``.  NaN if fewer than
        three active observations or no variation.  With ``use_loops=False`` a
        single value is computed over all observations and repeated on every row.

    site_solution : DataFrame
        The final 'absolute_gravity' solution for each site after adjustment, with
        solution statistics.

    """

    obs_solution: pd.DataFrame
    site_solution: pd.DataFrame
    loop_solution: pd.DataFrame
    observations_input: pd.DataFrame
    reference_sites_input: pd.DataFrame
    params: GSolveSolutionParameters

    def __init__(
        self,
        method: SolverMethod | int,
        use_loops: bool,
        calculate_calibration_factor: bool,
        percentile_clipping: float,
    ) -> None:
        self.params = GSolveSolutionParameters(
            method=method,
            use_loops=use_loops,
            percentile_clipping=percentile_clipping,
            calculate_calibration_factor=calculate_calibration_factor,
        )

    def set_inputs(self, obs: pd.DataFrame, ref_sites: pd.DataFrame) -> None:
        """Add input data used in the gsolve run."""
        self.observations_input = obs.copy()
        self.reference_sites_input = ref_sites.copy()

    def set_solutions(self, results: GSolveSolverReturn) -> None:
        """Set the results from a gsolve run."""
        (
            site_grav,
            obs_residuals,
            site_var,
            drift,
            baseline,
            calibration_factor,
            mask,
        ) = results

        if self.params.calculate_calibration_factor:
            if calibration_factor is None:
                msg = (
                    "calibration factor was not calculated but "
                    "calculate_calibration_factor is True."
                )
                raise ValueError(msg)
            # store the calculated calibration factor in the params object
            self.params.calculated_calibration_factor = calibration_factor

        # set up obs_solution dataframe
        obs = self.observations_input
        n_obs = obs.shape[0]
        self.obs_solution = pd.DataFrame(
            index=pd.Index(obs.index, name="obs_id"),
            data={
                "site_id": obs["site_id"].astype(str).to_numpy(),
                "loop": obs["loop"].astype(str).to_numpy(),
                "residual": np.atleast_1d(obs_residuals[:n_obs].squeeze()),
                "timedelta": obs["timedelta"].to_numpy(),
                "active": np.atleast_1d(mask),
            },
        )

        site_ids = obs.loc[mask, "site_id"].value_counts().sort_index()
        mask_gravity = ~np.isin(
            np.unique(obs["site_id"]),
            np.setdiff1d(np.unique(obs["site_id"]), site_ids.index),
        )

        self.site_solution = pd.DataFrame(
            index=site_ids.index,
            data={
                "n_obs": site_ids.to_numpy(),
                "absolute_gravity": np.atleast_1d(site_grav[mask_gravity].squeeze()),
                "variance": np.atleast_1d(site_var[mask_gravity].squeeze()),
                "stdev": np.sqrt(np.atleast_1d(site_var[mask_gravity].squeeze())),
                "stderr": np.divide(
                    np.sqrt(np.atleast_1d(site_var[mask_gravity])),
                    np.sqrt(site_ids.to_numpy()),
                ).squeeze(),
            },
        ).sort_index()

        loops = obs["loop"].value_counts().sort_index()
        self.loop_solution = pd.DataFrame(
            index=loops.index,
            data={
                "n_obs": loops.to_numpy(),
                "drift": np.atleast_1d(drift.squeeze()),
                "baseline": np.atleast_1d(baseline.squeeze()),
            },
        ).sort_index()
        self.loop_solution["r_squared"] = self._drift_r_squared()

    def _drift_r_squared(self) -> np.ndarray:
        """R² of the drift line for each loop, using active observations only.

        With ``use_loops=False`` a single drift curve is fit, so one R² is
        computed over all active observations and repeated for every loop row.
        """
        active = self.obs_solution.loc[self.obs_solution["active"]]
        if not self.params.use_loops:
            drift = float(self.loop_solution["drift"].iloc[0])
            r2 = _linear_drift_r_squared(active, drift)
            return np.full(len(self.loop_solution), r2)

        by_loop = dict(list(active.groupby("loop")))
        return np.array(
            [
                _linear_drift_r_squared(by_loop.get(str(loop), active.iloc[:0]), drift)
                for loop, drift in self.loop_solution["drift"].items()
            ]
        )

    def print_drift_fit_summary(self) -> None:
        """Print the drift rate and drift-fit R² for each loop to stdout."""
        active = self.obs_solution.loc[self.obs_solution["active"], "loop"]
        n_used = active.value_counts()
        loops = self.loop_solution.index
        table = pd.DataFrame(
            {
                "loop": loops.astype(str),
                "n_obs_used": [int(n_used.get(str(loop), 0)) for loop in loops],
                "drift": self.loop_solution["drift"].to_numpy(),
                "r_squared": self.loop_solution["r_squared"].to_numpy(),
            }
        )
        title = "Drift fit R² (active observations)"
        if not self.params.use_loops:
            title += ", single drift curve fit to all loops"
        body = table.to_string(index=False, float_format="{:.4f}".format)
        print(f"{title}:\n{body}")  # ruff: ignore[print]

    def plot_residual_cdf(
        self,
        loop: str | float | Sequence | None = None,
        unit: _PlotGravityUnit = "mGal",
        filename: FilePath | None = None,
        show: bool = True,
        ax: plt.Axes | None = None,
    ) -> plt.Axes:
        """
        Plot the empirical cumulative density function of residuals.

        Parameters
        ----------
        loop: str, Sequence[str], or None, default None
            The loop(s) to plot. If ``loop`` is None, plot cdf of each loop.
            If ``loop`` = "all", then ignore loops and plot cdf of combined data.
        unit: {'uGal', 'mGal'}, default 'mGal'
            If 'uGal', plot residuals in microGal's. If 'mGal', plot residuals
            in milliGal's.
        filename: str, default None
            If not None, save plot to ``filename``. The specified loop id is appended
            to the end of the filename (before suffix).
        show: bool, default True
            Show the plot in a new window.
        ax : matplotlib.axes.Axes, optional
            Plot data to ``ax`` if specified, otherwise instantiate a new Axes object.

        Returns
        -------
        matplotlib.axes.Axes
            The plot axes instance.

        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        elif isinstance(ax, plt.Axes):
            fig = ax.get_figure()
        else:
            msg = f"invalid type for ax: {type(ax).__name__}"
            raise TypeError(msg)

        m = self.obs_solution.active.eq(True) & self.obs_solution.residual.notna()
        df = self.obs_solution.loc[m].copy()

        unit_label: str = ""
        if isinstance(unit, str) and unit.lower() in {"ugal", "mgal"}:
            if unit.lower() == "ugal":
                df["residual"] *= 1000.0
                # drift *= 1000.0
                unit_label = "μGal"
                precision = ".01f"
            elif unit.lower() == "mgal":
                unit_label = "mGal"
                precision = ".04f"
        else:
            msg = f"unrecognized unit '{unit}'. Must be 'mGal' or 'uGal'"
            raise ValueError(msg)

        df_loops: list[str] = [str(l) for l in df["loop"].unique()]

        ax_title = "Distribution of residuals for"
        if loop is None:
            loops = df_loops
            ax_title = f"{ax_title} each loop"
        elif is_list_like(loop):
            loops: list[str] = [str(l) for l in loop]
        elif loop == "all":
            loops = ["all"]
            df["loop"] = "all"
            ax_title = f"{ax_title} all loops combined"
        else:
            loops = [str(loop)]
            ax_title = f"{ax_title} loop {loop}"

        for l in loops:
            if l not in df_loops:
                msg = f"loop '{loop}' not found in observation residuals."
                raise ValueError(msg)

        df = df.loc[df["loop"].isin(loops)]

        for l, loop_df in df.groupby("loop"):
            residuals = loop_df["residual"].to_numpy()
            label = (
                f"{l}: n={len(residuals)}, x̄={residuals.mean():<{precision}}, "
                f"σ={residuals.std():{precision}}"  # ruff: ignore[ambiguous-unicode-character-string]
            )
            if hasattr(ax, "ecdf"):
                ax.ecdf(residuals, label=label)
            else:
                x = np.sort(residuals)
                y = np.array(np.arange(len(x))) / len(x)
                ax.step(x, y, label=label)

        ax.set_title(ax_title)
        ax.set_xlabel(f"residual ({unit_label})")
        ax.set_ylabel("cumulative probability")
        ax.text(
            x=0.95,
            y=0.05,
            s=(
                f"method = {self.params.method}, "
                f"Percentile clipping = {self.params.percentile_clipping}"
            ),
            ha="right",
            va="top",
            transform=ax.transAxes,
            fontsize="small",
        )
        ax.legend(loc="best", fontsize="small", title_fontsize="small")

        if show:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.show()

        if filename is not None:
            fpath = pathlib.Path(filename)
            if len(loops) == 1:
                fpath = fpath.parent / f"{fpath.stem}_loop_{loops[0]}{fpath.suffix}"
            else:
                fpath = (
                    fpath.parent / f"{fpath.stem}_loops_{'_'.join(loops)}{fpath.suffix}"
                )

            fig.savefig(fpath, dpi=300)

        return ax

    @property
    def calibration_factor(self) -> float:
        """Convenience property to access the calculated calibration factor."""
        return float(np.asarray(self.params.calculated_calibration_factor).item())

    def plot_residual_drift(  # ruff: ignore[too-many-positional-arguments]
        self,
        loop: str | float,
        plot_drift: bool = True,
        unit: _PlotGravityUnit = "mGal",
        filename: FilePath | None = None,
        show: bool = True,
        ax: plt.Axes | None = None,
        **kwargs,
    ) -> plt.Axes:
        """
        Plot the residuals and drift curve.

        Parameters
        ----------
        loop : str | int | float
            The loop id to plot.
        plot_drift : bool, default True
            If True, plot the drift curve along with the residuals + drift.
            If False, plot only the residuals as stem plot.
        unit : {'uGal', 'mGal'}, default 'mGal'
            If 'uGal', plot residuals in microGal's. If 'mGal', plot residuals
            in milliGal's.
        filename : str, default None
            If not None, save plot to ``filename``. The specified loop id is appended
            to the end of the filename (before suffix).
        show : bool, default True
            Show the plot in a new window.
        ax : matplotlib.axes.Axes, optional
            Plot data to ``ax`` if specified, otherwise instantiate a new Axes object.
        **kwargs :
            Options to pass to the underlying matplotlib method.

              - ``plt.scatter`` if ``plot_drift=True``
              - ``plt.stem`` otherwise

        Returns
        -------
        matplotlib.axes.Axes
            The plot axes instance.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111)
        elif isinstance(ax, plt.Axes):
            fig = ax.get_figure()
        else:
            msg = f"invalid type for ax: {type(ax).__name__}"
            raise TypeError(msg)

        loop = str(loop)
        x_col: str = "timedelta"
        y_col: str = "residual"

        drift = float(self.loop_solution.loc[loop, "drift"])
        r_squared = float(self.loop_solution.loc[loop, "r_squared"])
        m_loop = self.obs_solution["loop"].eq(loop)
        m_active = self.obs_solution["active"].eq(True)

        df = self.obs_solution.loc[m_loop & m_active].copy()

        # todo: refactor this
        unit_label = None
        if isinstance(unit, str):
            if unit.lower() == "ugal":
                df["residual"] *= 1000.0
                drift *= 1000.0
                unit_label = "μGal"
                precision = ".01f"
            elif unit.lower() == "mgal":
                unit_label = "mGal"
                precision = ".04f"
        if unit_label is None:
            msg = f"unrecognized unit '{unit}'. Must be 'mGal' or 'uGal'"
            raise ValueError(msg)

        if plot_drift:
            drift_y = drift * df[x_col]
            _ = kwargs.setdefault("label", "residuals")
            _ = kwargs.setdefault("marker", ".")

            ax.scatter(df[x_col], df[y_col] + drift_y, **kwargs)
            ax.plot(
                df[x_col],
                drift_y,
                c="orange",
                label=(
                    f"drift curve ({drift:{precision}} {unit_label}/hr, "
                    f"R² = {r_squared:.3f})"
                ),
            )
            ax.set_ylabel(f"{y_col} + drift ({unit_label})")
            ax.set_title(
                f"Plot of the drift function and residuals for loop {loop}.\n"
                f"Drift = {drift:{precision}} {unit_label}/hour."
                f"Percentile clipping = {self.params.percentile_clipping:.1f}"
            )
        else:
            _ = kwargs.setdefault("label", "residuals")
            _ = kwargs.setdefault("markerfmt", ".")
            ax.stem(df[x_col], df[y_col], **kwargs)
            ax.set_ylabel(f"{y_col} ({unit_label})")

        ax.legend(loc="best")

        ax.set_title(f"Plot of the drift function and residuals for loop {loop}.")
        ax.set_xlabel("Time since start of loop (hours)")

        if show:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.show()

        if filename is not None:
            fpath = pathlib.Path(filename)
            fpath = fpath.parent / f"{fpath.stem}_loop_{loop}{fpath.suffix}"
            plt.savefig(fpath, dpi=300)

        return ax
