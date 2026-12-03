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
"""Functions and Classes for performing network adjustment of gravity data."""

from typing import Any

import numpy as np
import pandas as pd

from gsolve.core._typing import GSolveSolverReturn, SolverMethod
from gsolve.core.utils import GSolveUserWarning
from gsolve.gsolve_outputs import GSolveResults

__all__ = ["SolverMethod", "call_gsolve_calibration", "call_gsolve_lstsq"]


class GSolveSolverWarning(UserWarning):
    """Raised when gsolve may produce unreliable results."""


def call_gsolve_lstsq(
    obs: pd.DataFrame,
    ref_sites: pd.DataFrame,
    method: SolverMethod | int,
    percentile_clipping: float = 100,
    use_loops: bool = True,
    *,
    verbose: bool = True,
) -> GSolveResults:
    """Calculate drift and adjust gravity observations.

    Parameters
    ----------
    obs : DataFrame
        The gravity observations to be corrected. The DataFrame must
        include columns labeled `['site_id', 'gravity', 'timedelta', 'loop']`.
        Other columns are ignored.
    ref_sites : DataFrame
        The reference sites that gravity will be 'tied' to after drift
    method : SolverMethod | {1, 2, 3}
        The gsolve solution method to use. Accepts a ``SolverMethod``
        member or the equivalent ``int``. Available methods are:

            - ``SolverMethod.NORMAL`` (``1``) : Normal least squares
            - ``SolverMethod.DECOUPLED`` (``2``) : Decoupled least squares
            - ``SolverMethod.CONSTRAINED`` (``3``) : Constrained least squares

    percentile_clipping: float, default=100.0
        Exclude observations with residuals outside percentile range from
        the final gsolve solution. Must be between a value between 0 and 100.
        The default is 100.0, which means no clipping. Clipping is symmetric,
        so if 99.0 is specified, the upper and lower 0.5% of residuals are excluded.
    use_loops : bool, default True
        Control how survey loops are treated in the solution":

            - ``True`` : drift curves are fit to each loop.
            - ``False`` : a single drift curve is fit to all observations.

    verbose : bool, default True
        If True, print the drift rate and drift-fit R² for each loop when the
        solve finishes (see ``GSolveResults.print_drift_fit_summary``).

    Returns
    -------
    GSolveResults
        An object containing the computed drift curves, observation and
        site residuals, and the model run parameters.
    """
    # index in obs where ties are located
    m_ties = ref_sites.index.intersection(obs["site_id"].to_list())
    if m_ties.empty:
        msg = "no tie sites"
        raise ValueError(msg)
    ref_sites = ref_sites.loc[m_ties]

    # set up g_solver_lstsq input arguments - do this segmented so that can report
    # missing fields in a comfortable way.
    try:
        kwargs: dict[str, Any] = {
            "obs_g": obs["gravity"].to_numpy(),
            "obs_site_id": obs["site_id"].to_numpy(),
            "obs_timedelta": obs["timedelta"].to_numpy(),
            "use_loops": use_loops,
            "obs_loop": obs["loop"].to_numpy(),
            "method": method,
            "calculate_calibration_factor": False,
            "percentile_clipping": percentile_clipping,
            "obs_g_not_detided": None,
        }
    except KeyError as e:
        msg = f"obs dataframe missing required column {e}"
        raise KeyError(msg) from e

    try:
        kwargs["ties_site_id"] = ref_sites.index.to_numpy()
        kwargs["ties_g"] = (
            ref_sites.loc[:, "reference_gravity"].astype(float).to_numpy()
        )
    except KeyError as e:
        msg = f"ref_sites dataframe missing required column {e}"
        raise KeyError(msg) from e

    results = g_solver_lstsq(**kwargs)

    results_obj = GSolveResults(
        method=method,
        use_loops=use_loops,
        calculate_calibration_factor=False,
        percentile_clipping=percentile_clipping,
    )
    results_obj.set_inputs(obs, ref_sites)
    results_obj.set_solutions(results)
    if verbose:
        results_obj.print_drift_fit_summary()
    return results_obj


def call_gsolve_calibration(
    obs: pd.DataFrame,
    ref_sites: pd.DataFrame,
    method: SolverMethod | int = SolverMethod.DECOUPLED,
    percentile_clipping: float = 100,
    use_loops: bool = True,
    *,
    verbose: bool = True,
) -> GSolveResults:
    """Calculate calibration factor for a gravity meter.

    .. warning:: Site, loop, and observation gravity values produced during a meter calibration
      solution should only be used to QC the returned calibration factor.

    Parameters
    ----------
    obs : DataFrame
        The gravity observations to be corrected. The DataFrame must include
        columns labeled ``'site_id'``, ``'gravity'``, ``'timedelta'``, ``'loop'``, and
        ``'gravity_not_detided'``. Other columns are ignored.
    ref_sites : DataFrame
        The reference sites that gravity will be 'tied' to after drift
    method : SolverMethod | {1, 2, 3}
        The gsolve solution method to use. Accepts a ``SolverMethod``
        member or the equivalent ``int``. Available methods are:

            - ``SolverMethod.NORMAL`` (``1``) : Normal least squares
            - ``SolverMethod.DECOUPLED`` (``2``) : Decoupled least squares
            - ``SolverMethod.CONSTRAINED`` (``3``) : Constrained least squares

    percentile_clipping: float, default=100.0
        Exclude observations with residuals outside percentile range from
        the final gsolve solution. Must be a value between 0 and 100.
        The default is 100.0, which means no clipping. Clipping is symmetric,
        so if 99.0 is specified, the upper and lower 0.5% of residuals are excluded.
    use_loops : bool, default True
        Control how survey loops are treated in the solution:

            - ``True`` : drift curves are fit to each loop.
            - ``False`` : a single drift curve is fit to all observations.

    verbose : bool, default True
        If True, print the drift rate and drift-fit R² for each loop when the
        solve finishes (see ``GSolveResults.print_drift_fit_summary``).

    Returns
    -------
    GSolveResults
        An object containing solution outputs:

            - `obs_solution` (DataFrame) : solution for each observation
            - `site_solution` (DataFrame) : aggregated solution and residuals for each site
            - `loop_solution` (DataFrame) : drift curve for each loop
            - `params` (SolveSolutionParameters) :  the model run parameters.

        The calibration factor is included in ``params`` attribute.
    """
    # index in obs where ties are located
    m_ties = ref_sites.index.intersection(obs["site_id"].to_list())
    if m_ties.empty:
        msg = "no tie sites"
        raise ValueError(msg)
    ref_sites = ref_sites.loc[m_ties]

    # set up g_solver_lstsq input arguments
    try:
        kwargs: dict[str, Any] = {
            "obs_g": obs["gravity"].to_numpy(),
            "obs_site_id": obs["site_id"].to_numpy(),
            "obs_timedelta": obs["timedelta"].to_numpy(),
            "use_loops": use_loops,
            "obs_loop": obs["loop"].to_numpy(),
            "method": method,
            "calculate_calibration_factor": True,
            "percentile_clipping": percentile_clipping,
            "obs_g_not_detided": obs["meter_reading_mgal"].to_numpy(),
        }
    except KeyError as e:
        msg = f"obs dataframe missing required column {e}"
        raise KeyError(msg) from e

    try:
        kwargs["ties_site_id"] = ref_sites.index.to_numpy()
        kwargs["ties_g"] = (
            ref_sites.loc[:, "reference_gravity"].astype(float).to_numpy()
        )
    except KeyError as e:
        msg = f"c dataframe missing required column {e}"
        raise KeyError(msg) from e

    results = g_solver_lstsq(**kwargs)

    results_obj = GSolveResults(
        method=method,
        use_loops=use_loops,
        calculate_calibration_factor=True,
        percentile_clipping=percentile_clipping,
    )
    results_obj.set_inputs(obs, ref_sites)
    results_obj.set_solutions(results)
    if verbose:
        results_obj.print_drift_fit_summary()
    return results_obj


def g_solver_lstsq(  # ruff: ignore[too-many-positional-arguments]
    obs_g: np.ndarray,
    obs_site_id: np.ndarray,
    obs_timedelta: np.ndarray,
    ties_site_id: np.ndarray,
    ties_g: np.ndarray,
    obs_loop: np.ndarray,
    use_loops: bool,
    method: SolverMethod | int,
    calculate_calibration_factor: bool,
    obs_g_not_detided: np.ndarray | None = None,
    percentile_clipping: float = 100.0,
) -> GSolveSolverReturn:
    """Least squares solution for gravity drift.

    Parameters
    ----------
    obs_g : ndarray (float)
        Gravity observations.
    obs_site_id : ndarray
        ``site_id`` of the gravity observations.
    obs_timedelta : ndarray (float)
        Time delta of the gravity observations.
    ties_site_id : ndarray
        ``site_id`` of the tie sites.
    ties_g : ndarray (float)
        Reference gravity at tie sites.
    obs_loop : ndarray (str)
        Loop id for each observation.
    use_loops : bool
        Control how survey loops are treated in the solution.
        If ``True``, drift curves are fit to each loop.
        If ``False``, a single drift curve is fit to all observations.
    method : SolverMethod | {1, 2, 3}
        The gsolve solution method to use. Accepts a ``SolverMethod``
        member or the equivalent ``int``. Available methods are:

            - ``SolverMethod.NORMAL`` (``1``) : Normal least squares
            - ``SolverMethod.DECOUPLED`` (``2``) : Decoupled least squares
            - ``SolverMethod.CONSTRAINED`` (``3``) : Constrained least squares
    calculate_calibration_factor : bool
        Calculate gravity meter calibration factor.
    obs_g_not_detided : ndarray
        The gravity observations specified in ``obs_g`` converted to milligals,
        but without any tidal corrections, calibration_factor or other corrections
        applied.
    percentile_clipping : float, default = 100.0
        Exclude observations with residuals outside percentile range from
        the gsolve solution. Must be between a value between 0 and 100.0 inclusive.
        If 100, no data are excluded. If 99.0, the upper and lower 0.5% of are excluded.

    Returns
    -------
    gravity : ndarray
        Corrected gravity value for each site.
    residuals : ndarray
        Residuals of each gravity observation.
    gravity_var : ndarray
        Variance of the estimated gravity values  for each site.
    drift : ndarray
        The drift gradient for each loop.
    baseline :
        The baseline shift for each loop.
    calibration_factor : float or None,
        The calculated ``calibration_factor``  if ``calculate_calibration_factor``
        is True, otherwise None.
    mask : ndarray
        Boolean array indicating whether an observation was included in the solution
        (True) or was excluded after ``percentile_clipping`` (False)

    See Also
    --------
    call_gsolve_lstsq :
    call_gsolve_calibration :
    gsolve.GravitySurvey.solve_calibration_factor :

    """
    try:
        method = SolverMethod(method)
    except ValueError:
        valid_methods = tuple(int(m) for m in SolverMethod)
        msg = f"invalid method '{method}', must be one of {valid_methods}"
        raise ValueError(msg) from None

    percentile_clipping = float(percentile_clipping)
    if percentile_clipping < 0.0 or percentile_clipping > 100.0:
        msg = (
            f"invalid percentile value {percentile_clipping}, "
            "must be between 0 and 100 inclusive"
        )
        raise ValueError(msg)

    n_obs = np.size(obs_g)
    n_ties = np.size(ties_site_id)
    site_ids = np.unique(obs_site_id)
    n_sites = np.size(site_ids)

    mask = np.ones((n_obs,), dtype=bool)

    # Index of each observation's drift/baseline parameters: one pair per loop,
    # or a single pair shared by every observation when use_loops is False.
    if use_loops:
        loop_ids, obs_loop_index = np.unique(obs_loop, return_inverse=True)
        n_loops = len(loop_ids)
    else:
        obs_loop_index = np.zeros(n_obs, dtype=int)
        n_loops = 1

    if calculate_calibration_factor:
        n_parameters = n_sites + (2 * n_loops) + 1
    else:
        n_parameters = n_sites + (2 * n_loops)

    if method in {SolverMethod.NORMAL, SolverMethod.DECOUPLED}:
        n_constraints = n_sites
    else:
        n_constraints = n_ties

    # Predefine design and constraint matrices and right hand vectors
    A = np.zeros((n_obs, n_parameters))
    b = np.zeros((n_obs, 1))
    C = np.zeros((n_constraints, n_parameters))
    d = np.zeros((n_constraints, 1))

    # Gravity values
    for i in range(n_obs):
        for j in range(n_sites):
            if obs_site_id[i] == site_ids[j]:
                A[i, j] = 1
                b[i] = obs_g[i]
            if method == SolverMethod.DECOUPLED:
                # Loop to decouple Tie Stations from the rest of the equations
                for k in range(n_ties):
                    if obs_site_id[i] == ties_site_id[k]:
                        A[i, j] = 0
                        b[i] = obs_g[i] - ties_g[k]
                        break

        # Gravimeter zero-reading and drift
        n = int(obs_loop_index[i])
        A[i, n_sites + (2 * n)] = -1
        A[i, n_sites + (2 * n) + 1] = -float(obs_timedelta[i])

        # Calibration factor
        if calculate_calibration_factor:
            if obs_g_not_detided is None:
                msg_0 = (
                    "obs_g_not_detided must be provided when "
                    "calculate_calibration_factor is True"
                )
                raise ValueError(msg_0)
            A[i, n_sites + (2 * n_loops)] = float(obs_g_not_detided[i])

    # Ties to absolute sites
    for k in range(n_sites):
        for j in range(n_ties):
            if site_ids[k] == ties_site_id[j]:
                if method in {SolverMethod.NORMAL, SolverMethod.DECOUPLED}:
                    C[k, k] = 1
                    d[k] = ties_g[j]
                    break
                if method == SolverMethod.CONSTRAINED:
                    C[j, k] = 1
                    d[j] = ties_g[j]

    ###############################################################
    # Combine design and constraint matrices and right hand vectors
    if method in {SolverMethod.NORMAL, SolverMethod.DECOUPLED}:
        E = np.vstack((A, C))
        f = np.vstack((b, d))
    else:  # method 3
        E = np.vstack(
            (
                np.hstack((np.dot(A.T, A), C.T)),
                np.hstack((C, np.zeros(shape=(n_constraints, n_constraints)))),
            )
        )
        f = np.vstack((np.dot(A.T, b), d))

    #####################################
    # Least-square solution of the system

    # Filter observations
    if percentile_clipping < 100.0:
        # Preliminary adjustment
        solution, _, _, _ = np.linalg.lstsq(E, f, rcond=None)
        # Preliminary residuals
        residuals = b - np.dot(A, solution[:n_parameters])

        # Define percentile clipping interval
        # TODO: Should this be done using residual**2 and clip upper only?
        perc = (100.0 - percentile_clipping) / 2
        ci_l = np.percentile(residuals[:n_obs], perc)
        ci_h = np.percentile(residuals[:n_obs], 100.0 - perc)

        # Build mask of outliers
        mask = ((residuals[:n_obs] > ci_l) & (residuals[:n_obs] < ci_h)).flatten()
        _check_post_clip_data_are_ok(
            mask=mask,
            obs_site_id=obs_site_id,
            ties_site_id=ties_site_id,
            obs_loop=obs_loop,
            use_loops=use_loops,
        )
        # Mask outliers
        A[:n_obs, :][~mask] = 0
        b[:n_obs, :][~mask] = 0
        # Redefine number of observations
        n_obs = np.sum(mask)

        ###############################################################
        # Re-combine design and constraint matrices and right hand vectors
        if method in {SolverMethod.NORMAL, SolverMethod.DECOUPLED}:
            E = np.vstack((A, C))
            f = np.vstack((b, d))
        else:
            E = np.vstack(
                (
                    np.hstack((np.dot(A.T, A), C.T)),
                    np.hstack((C, np.zeros(shape=(n_constraints, n_constraints)))),
                )
            )
            f = np.vstack((np.dot(A.T, b), d))

    # Main adjustment
    solution, _, _, _ = np.linalg.lstsq(E, f, rcond=None)
    # Compute residuals
    residuals = b - np.dot(A, solution[:n_parameters])
    # Compute the residual sum of squares
    rss = np.dot(residuals.T, residuals).squeeze()

    # Estimates standard errors of the parameters
    # Extracts diagonal elements of the inverted normal matrix
    Pv = np.linalg.pinv(np.dot(E.T, E)).diagonal()
    # Computes squared unit weight
    sigma_0_squared = rss / (n_obs + n_ties - n_parameters)
    # Variance of the estimated parameters
    var = sigma_0_squared * Pv
    # Round to zero tiny negative variance
    tol = 10**-16
    var[np.abs(var) < tol] = 0

    # Extract values from the solution vector
    gravity = solution[:n_sites]
    gravity_var = var[:n_sites]

    indices = np.arange(n_sites, n_sites + 2 * n_loops, 2)
    baseline = np.atleast_1d(solution[indices].squeeze())
    drift = np.atleast_1d(solution[indices + 1].squeeze())

    if calculate_calibration_factor:
        calibration_factor = float((1 - solution[n_sites + 2 * n_loops]).item())
    else:
        calibration_factor = None

    return gravity, residuals, gravity_var, drift, baseline, calibration_factor, mask


def _check_post_clip_data_are_ok(
    mask: np.ndarray[tuple[int]],
    obs_site_id: np.ndarray[tuple[int]],
    ties_site_id: np.ndarray[tuple[int]],
    obs_loop: np.ndarray[tuple[int]],
    use_loops: bool,
) -> bool:
    """Check if percentile clipping does damage."""
    warner = GSolveUserWarning(
        prefix="After percentile clipping:", default_category=GSolveSolverWarning
    )
    obs_site_id_remain = obs_site_id[mask]
    obs_loop_remain = obs_loop[mask]

    # warn about site removal
    if len(dropped_sites := np.setdiff1d(obs_site_id, obs_site_id_remain)) > 0:
        warner.warn(f"sites were completely removed: {dropped_sites}")

    # ensure all tie sites made it
    dropped_ties = np.intersect1d(ties_site_id, obs_site_id_remain)
    if len(dropped_ties) == 0:
        msg = (
            "All reference sites were completely removed due to "
            f"percentile clipping: {dropped_ties}"
        )
        raise ValueError(msg)

    if len(dropped_ties) < len(ties_site_id):
        warner.warn(
            f"{len(dropped_ties)} of {len(ties_site_id)} reference sites "
            f"were completely: {dropped_ties})"
        )

    # if using loops and there was actually more than 1 loop
    # - check that loops were not completely removed
    # - check that loops have common stations or include a ref site

    # if use_loops and have > 1 loops, then check_loops
    check_loops = use_loops and not (obs_loop[0] == obs_loop).all()
    if check_loops:
        if len(dropped_loops := np.setdiff1d(obs_loop, obs_loop_remain)) > 0:
            warner.warn(f"some loops were completely removed: {dropped_loops}")

        # check if loops are now isolated from rest of survey
        for loop_id in np.unique(obs_loop_remain):
            m_pre = obs_loop == loop_id
            m_post = obs_loop_remain == loop_id

            in_other_loops_pre = np.intersect1d(obs_site_id[m_pre], obs_site_id[~m_pre])
            in_other_loops_pre = len(in_other_loops_pre) > 0
            in_other_loops_post = np.intersect1d(
                obs_site_id_remain[m_post], obs_site_id_remain[~m_post]
            )
            in_other_loops_post = len(in_other_loops_post) > 0

            has_ref_gravity_pre = np.isin(ties_site_id, obs_site_id[m_pre]).any()
            has_ref_gravity_post = np.isin(
                ties_site_id, obs_site_id_remain[m_post]
            ).any()

            isolated_loop_pre = not in_other_loops_pre and not has_ref_gravity_pre
            isolated_loop_post = not in_other_loops_post and not has_ref_gravity_post

            if isolated_loop_pre:
                # Already isolated so, nothing will have changed
                continue
            if isolated_loop_post:
                warner.warn(
                    f"loop '{loop_id}' has no sites in common with the rest of survey"
                )

            if has_ref_gravity_pre and not has_ref_gravity_post:
                warner.warn(f"all reference sites removed from loop '{loop_id}'")

    return warner.count == 0
