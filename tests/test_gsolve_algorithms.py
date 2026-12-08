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

"""Tests for solver core logic in gsolve.gsolve_algorithms."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from gsolve.core._typing import SolverMethod
from gsolve.gsolve_algorithms import (
    GSolveSolverWarning,
    _check_post_clip_data_are_ok,
    call_gsolve_calibration,
    call_gsolve_lstsq,
    g_solver_lstsq,
)
from gsolve.gsolve_outputs import GSolveResults


def _obs_df(include_meter_reading: bool = False) -> pd.DataFrame:
    """Create a small, stable observation set for solver tests."""
    data: dict[str, object] = {
        "site_id": ["A", "B", "A", "B", "A", "B"],
        "gravity": [1000.0, 1002.0, 1001.0, 1003.0, 1001.5, 1003.5],
        "timedelta": [0.0, 0.5, 1.0, 0.0, 0.5, 1.0],
        "loop": ["L1", "L1", "L1", "L2", "L2", "L2"],
    }
    if include_meter_reading:
        data["meter_reading_mgal"] = [
            1000.0,
            1002.1,
            1000.9,
            1003.1,
            1001.6,
            1003.4,
        ]
    return pd.DataFrame(data)


def _ref_df(index: list[str] | None = None) -> pd.DataFrame:
    """Create a reference-site table keyed by site_id index."""
    if index is None:
        index = ["A", "B"]
    grav = [1000.2 + i for i in range(len(index))]
    return pd.DataFrame(
        {"reference_gravity": grav},
        index=pd.Index(index, name="site_id"),
    )


def _solver_inputs(n_obs: int = 6, use_two_loops: bool = True) -> dict:
    """Build raw ndarray inputs for direct g_solver_lstsq tests."""
    site_ids = np.array(["A", "B", "A", "B", "A", "B"][:n_obs])
    obs_loop = np.array(["L1", "L1", "L1", "L2", "L2", "L2"][:n_obs])
    if not use_two_loops:
        obs_loop = np.array(["L1"] * n_obs)

    return {
        "obs_g": np.array([1000.0, 1002.0, 1001.0, 1003.0, 1001.5, 1003.5][:n_obs]),
        "obs_site_id": site_ids,
        "obs_timedelta": np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0][:n_obs]),
        "ties_site_id": np.array(["A", "B"]),
        "ties_g": np.array([1000.2, 1001.2]),
        "obs_loop": obs_loop,
    }


def _solver_inputs_robust() -> dict:
    """Build a better-conditioned synthetic dataset for clipping tests."""

    site_ids = np.array(["A", "B", "C"] * 6)
    obs_loop = np.array((["L1"] * 6) + (["L2"] * 6) + (["L3"] * 6))
    obs_timedelta = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5] * 3)
    obs_g = np.array(
        [
            1000.0,
            1001.8,
            1003.4,
            1000.6,
            1002.2,
            1003.8,
            1000.2,
            1002.0,
            1003.6,
            1000.8,
            1002.4,
            1004.0,
            1000.3,
            1002.1,
            1003.7,
            1000.9,
            1002.5,
            1060.0,
        ]
    )

    return {
        "obs_g": obs_g,
        "obs_site_id": site_ids,
        "obs_timedelta": obs_timedelta,
        "ties_site_id": np.array(["A", "B", "C"]),
        "ties_g": np.array([1000.2, 1001.2, 1002.2]),
        "obs_loop": obs_loop,
    }


class TestCallGSolveLstsq:
    def test_no_tie_sites_raises(self) -> None:
        obs = _obs_df()
        ref = _ref_df(index=["X", "Y"])

        with pytest.raises(ValueError, match="no tie sites"):
            call_gsolve_lstsq(obs=obs, ref_sites=ref, method=1)

    def test_missing_input_column_raises(self) -> None:
        obs = _obs_df()
        ref = _ref_df()

        with pytest.raises(KeyError, match="obs dataframe missing required column"):
            call_gsolve_lstsq(
                obs=obs.rename(columns={"gravity": "xx_gravity"}),
                ref_sites=ref,
                method=1,
            )

        with pytest.raises(
            KeyError, match="ref_sites dataframe missing required column"
        ):
            call_gsolve_lstsq(
                obs=obs,
                ref_sites=ref.rename(columns={"reference_gravity": "xx"}),
                method=1,
            )

    def test_returns_gsolve_results_object(self) -> None:
        obs = _obs_df()
        ref = _ref_df()

        result = call_gsolve_lstsq(
            obs=obs,
            ref_sites=ref,
            method=2,
            use_loops=True,
            percentile_clipping=100.0,
        )

        assert isinstance(result, GSolveResults)
        assert result.params.method == 2
        assert result.obs_solution.shape[0] == obs.shape[0]
        assert set(result.site_solution.index) == {"A", "B"}

    def test_verbose_prints_drift_fit_summary(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        call_gsolve_lstsq(obs=_obs_df(), ref_sites=_ref_df(), method=1)

        assert "Drift fit R²" in capsys.readouterr().out

    def test_verbose_false_prints_nothing(self, capsys: pytest.CaptureFixture) -> None:
        call_gsolve_lstsq(obs=_obs_df(), ref_sites=_ref_df(), method=1, verbose=False)

        assert capsys.readouterr().out == ""  # ruff: ignore[compare-to-empty-string]


class TestCallGSolveCalibration:
    def test_verbose_prints_drift_fit_summary(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        obs = _obs_df(include_meter_reading=True)
        call_gsolve_calibration(obs=obs, ref_sites=_ref_df(), method=1)

        assert "Drift fit R²" in capsys.readouterr().out

    def test_verbose_false_prints_nothing(self, capsys: pytest.CaptureFixture) -> None:
        obs = _obs_df(include_meter_reading=True)
        call_gsolve_calibration(obs=obs, ref_sites=_ref_df(), method=1, verbose=False)

        assert capsys.readouterr().out == ""  # ruff: ignore[compare-to-empty-string]

    def test_no_tie_sites_raises(self) -> None:
        obs = _obs_df(include_meter_reading=True)
        ref = _ref_df(index=["X", "Y"])

        with pytest.raises(ValueError, match="no tie sites"):
            call_gsolve_lstsq(obs=obs, ref_sites=ref, method=1)

    def test_returns_gsolve_results_object(self) -> None:
        obs = _obs_df(include_meter_reading=True)
        ref = _ref_df()

        result = call_gsolve_calibration(
            obs=obs,
            ref_sites=ref,
            method=2,
            use_loops=True,
            percentile_clipping=100.0,
        )

        assert isinstance(result, GSolveResults)
        assert result.params.method == 2
        assert result.obs_solution.shape[0] == obs.shape[0]
        assert set(result.site_solution.index) == {"A", "B"}

    def test_returns_calibration_as_float(self) -> None:
        obs = _obs_df(include_meter_reading=True)
        ref = _ref_df()

        result = call_gsolve_calibration(
            obs=obs,
            ref_sites=ref,
            method=1,
        )

        assert isinstance(result.calibration_factor, float)
        assert np.isfinite(result.calibration_factor)

    def test_missing_input_column_raises(self) -> None:
        obs = _obs_df(include_meter_reading=True)
        ref = _ref_df()

        with pytest.raises(KeyError, match="obs dataframe missing required column"):
            call_gsolve_lstsq(
                obs=obs.rename(columns={"gravity": "xx_gravity"}),
                ref_sites=ref,
                method=1,
            )

        with pytest.raises(
            KeyError, match="ref_sites dataframe missing required column"
        ):
            call_gsolve_lstsq(
                obs=obs,
                ref_sites=ref.rename(columns={"reference_gravity": "xx"}),
                method=1,
            )


class TestGSolverLstsqValidation:
    def test_invalid_method_raises(self) -> None:
        kwargs = _solver_inputs()

        with pytest.raises(ValueError, match="invalid method"):
            g_solver_lstsq(
                **kwargs,
                method=99,
                use_loops=True,
                calculate_calibration_factor=False,
            )

    @pytest.mark.parametrize("percentile", [-0.1, 100.1])
    def test_invalid_percentile_raises(self, percentile: float) -> None:
        kwargs = _solver_inputs()

        with pytest.raises(ValueError, match="must be between 0 and 100 inclusive"):
            g_solver_lstsq(
                **kwargs,
                method=1,
                use_loops=True,
                calculate_calibration_factor=False,
                percentile_clipping=percentile,
            )

    def test_missing_non_detided_values_raises_for_calibration(self) -> None:
        kwargs = _solver_inputs()

        with pytest.raises(ValueError, match="obs_g_not_detided must be provided"):
            g_solver_lstsq(
                **kwargs,
                method=1,
                use_loops=True,
                calculate_calibration_factor=True,
                obs_g_not_detided=None,
            )


class TestGSolverLstsqBranches:
    def test_use_loops_false_returns_single_loop_terms(self) -> None:
        kwargs = _solver_inputs(use_two_loops=False)
        gravity, residuals, gravity_var, drift, baseline, cal, mask = g_solver_lstsq(
            **kwargs,
            method=1,
            use_loops=False,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )

        assert gravity.shape == (2, 1)
        assert residuals.shape[0] == kwargs["obs_g"].shape[0]
        assert gravity_var.shape[0] == 2
        assert drift.shape == (1,)
        assert baseline.shape == (1,)
        assert cal is None
        assert mask.dtype == bool
        assert np.all(mask)

    def test_use_loops_false_recovers_drift_across_multiple_loops(self) -> None:
        """Regression: a single drift curve must be fit when loop ids are not 1.

        Readings are true gravity (A=1000, B=1002) plus 0.05 mGal/hr drift in
        both loops. The design matrix models obs = g - baseline - drift * t, so
        the solved drift is -0.05 and the residuals are zero.
        """
        timedelta = np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0])
        site_ids = np.array(["A", "B", "A", "B", "A", "B"])
        true_g = np.where(site_ids == "A", 1000.0, 1002.0)

        gravity, residuals, _, drift, baseline, _, _ = g_solver_lstsq(
            obs_g=true_g + 0.05 * timedelta,
            obs_site_id=site_ids,
            obs_timedelta=timedelta,
            obs_loop=np.array(["L1", "L1", "L1", "L2", "L2", "L2"]),
            ties_site_id=np.array(["A"]),
            ties_g=np.array([1000.0]),
            method=1,
            use_loops=False,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )

        assert drift.shape == (1,)
        assert drift[0] == pytest.approx(-0.05)
        assert baseline[0] == pytest.approx(0.0, abs=1e-9)
        np.testing.assert_allclose(gravity.ravel(), [1000.0, 1002.0])
        np.testing.assert_allclose(residuals[:6].ravel(), 0.0, atol=1e-9)

    def test_method_3_executes_and_returns_expected_shapes(self) -> None:
        kwargs = _solver_inputs(use_two_loops=True)
        gravity, residuals, gravity_var, drift, baseline, cal, mask = g_solver_lstsq(
            **kwargs,
            method=3,
            use_loops=True,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )

        assert gravity.shape[0] == 2
        assert residuals.shape[0] == kwargs["obs_g"].shape[0]
        assert gravity_var.shape[0] == 2
        assert drift.shape == (2,)
        assert baseline.shape == (2,)
        assert cal is None
        assert np.all(np.isfinite(gravity))
        assert np.all(np.isfinite(gravity_var))
        assert mask.shape[0] == kwargs["obs_g"].shape[0]

    def test_percentile_100_keeps_all_observations(self) -> None:
        kwargs = _solver_inputs()
        _, _, _, _, _, _, mask = g_solver_lstsq(
            **kwargs,
            method=2,
            use_loops=True,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )
        assert np.all(mask)

    def test_percentile_clipping_excludes_outlier(self) -> None:
        kwargs = _solver_inputs(n_obs=6)
        kwargs["obs_g"] = np.array([1000.0, 1002.0, 1001.0, 1003.0, 1001.5, 1200.0])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, _, _, _, _, mask = g_solver_lstsq(
                **kwargs,
                method=1,
                use_loops=True,
                calculate_calibration_factor=False,
                percentile_clipping=80.0,
            )

        assert mask.shape[0] == kwargs["obs_g"].shape[0]
        assert np.sum(~mask) >= 1

    def test_percentile_clipping_robust_geometry_has_finite_outputs(self) -> None:
        kwargs = _solver_inputs_robust()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gravity, residuals, gravity_var, drift, baseline, cal, mask = (
                g_solver_lstsq(
                    **kwargs,
                    method=1,
                    use_loops=True,
                    calculate_calibration_factor=False,
                    percentile_clipping=95.0,
                )
            )

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not runtime_warnings
        assert gravity.shape[0] == 3
        assert residuals.shape[0] == kwargs["obs_g"].shape[0]
        assert gravity_var.shape[0] == 3
        assert drift.shape == (3,)
        assert baseline.shape == (3,)
        assert cal is None
        assert np.sum(mask) >= 7
        assert np.sum(~mask) >= 1
        assert np.all(np.isfinite(gravity))
        assert np.all(np.isfinite(gravity_var))


class TestCheckPostClipDataAreOk:
    """Tests for the post-clipping sanity checker `_check_post_clip_data_are_ok`.

    Inputs are plain numpy arrays. The `mask` selects observations retained
    after percentile clipping; the checker warns (via `GSolveSolverWarning`)
    or raises when clipping degrades the network geometry.
    """

    def test_clean_data_returns_true_without_warnings(self) -> None:
        """Nothing dropped: returns True and issues no warnings."""
        obs_site_id = np.array(["A", "B", "A", "B"])
        obs_loop = np.array(["L1", "L1", "L1", "L1"])
        ties_site_id = np.array(["A"])
        mask = np.array([True, True, True, True])

        with warnings.catch_warnings():
            warnings.simplefilter("error", GSolveSolverWarning)
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=False,
            )

        assert result is True

    def test_dropped_site_warns_and_returns_false(self) -> None:
        """A site fully removed by the mask warns and returns False."""
        obs_site_id = np.array(["A", "B", "C", "A", "B"])
        obs_loop = np.array(["L1", "L1", "L1", "L1", "L1"])
        ties_site_id = np.array(["A"])
        # every observation of site "C" is clipped
        mask = np.array([True, True, False, True, True])

        with pytest.warns(GSolveSolverWarning, match="sites were completely removed"):
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=False,
            )

        assert result is False

    def test_all_ties_removed_raises_value_error(self) -> None:
        """Removing every reference/tie site raises ValueError."""
        obs_site_id = np.array(["A", "B", "A", "B"])
        obs_loop = np.array(["L1", "L1", "L1", "L1"])
        ties_site_id = np.array(["A"])
        # all observations of tie site "A" are clipped
        mask = np.array([False, True, False, True])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="All reference sites were completely"):
                _check_post_clip_data_are_ok(
                    mask=mask,
                    obs_site_id=obs_site_id,
                    ties_site_id=ties_site_id,
                    obs_loop=obs_loop,
                    use_loops=False,
                )

    def test_some_ties_removed_warns_and_returns_false(self) -> None:
        """Removing some (but not all) tie sites warns and returns False."""
        obs_site_id = np.array(["A", "B", "C", "A", "B", "C"])
        obs_loop = np.array(["L1", "L1", "L1", "L1", "L1", "L1"])
        ties_site_id = np.array(["A", "B"])
        # tie site "B" is fully clipped, tie site "A" survives
        mask = np.array([True, False, True, True, False, True])

        with pytest.warns(GSolveSolverWarning) as record:
            # , match="reference sites were completely"):
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=False,
            )
        assert any("reference sites were completely" in str(r.message) for r in record)
        assert result is False

    def test_dropped_loop_warns_and_returns_false(self) -> None:
        """With use_loops and >1 loop, a fully removed loop warns."""
        obs_site_id = np.array(["A", "B", "A", "B", "A", "B"])
        obs_loop = np.array(["L1", "L1", "L2", "L2", "L3", "L3"])
        ties_site_id = np.array(["A", "B"])
        # loop "L3" is entirely clipped while two loops remain
        mask = np.array([True, True, True, True, False, False])

        with pytest.warns(
            GSolveSolverWarning, match="some loops were completely removed"
        ):
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=True,
            )

        assert result is False

    def test_loop_loses_common_sites_warns_and_returns_false(self) -> None:
        """A surviving loop stripped of its reference anchor warns.

        When a connected loop loses its only reference site after clipping
        (while still sharing a site with the rest of the survey), the checker
        emits the "no sites in common" warning. In the current implementation
        this is coupled with the reference-removal warning below.
        """
        # L1 = {A, B, C}, L2 = {A, B, D}; the only tie site "A" is in both loops.
        obs_site_id = np.array(["A", "B", "C", "A", "B", "D"])
        obs_loop = np.array(["L1", "L1", "L1", "L2", "L2", "L2"])
        ties_site_id = np.array(["A"])
        # Clip tie "A" from L2 only; "A" survives globally via L1.
        mask = np.array([True, True, True, False, True, True])

        with pytest.warns(
            GSolveSolverWarning, match="all reference sites removed from loop"
        ):
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=True,
            )

        assert result is False

    def test_all_reference_sites_removed_from_loop_warns(self) -> None:
        """A loop that loses all its reference sites warns and returns False."""
        # L1 = {A, B, C}, L2 = {A, B, D}; the only tie site "A" is in both loops.
        obs_site_id = np.array(["A", "B", "C", "A", "B", "D"])
        obs_loop = np.array(["L1", "L1", "L1", "L2", "L2", "L2"])
        ties_site_id = np.array(["A"])
        # Clip tie "A" from L2 only; "A" survives globally via L1.
        mask = np.array([True, True, True, False, True, True])

        with pytest.warns(
            GSolveSolverWarning, match="all reference sites removed from loop"
        ):
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=True,
            )

        assert result is False

    def test_single_loop_skips_loop_checks(self) -> None:
        """With only one loop, loop-specific checks are skipped even if use_loops."""
        obs_site_id = np.array(["A", "B", "A", "B"])
        obs_loop = np.array(["L1", "L1", "L1", "L1"])
        ties_site_id = np.array(["A", "B"])
        mask = np.array([True, True, True, True])

        with warnings.catch_warnings():
            warnings.simplefilter("error", GSolveSolverWarning)
            result = _check_post_clip_data_are_ok(
                mask=mask,
                obs_site_id=obs_site_id,
                ties_site_id=ties_site_id,
                obs_loop=obs_loop,
                use_loops=True,
            )

        assert result is True


class TestSolverMethodEnum:
    """The solver method enum and its interchangeability with plain ints."""

    def test_members_have_expected_values(self) -> None:
        assert SolverMethod.NORMAL == 1
        assert SolverMethod.DECOUPLED == 2
        assert SolverMethod.CONSTRAINED == 3

    def test_int_coerces_to_member(self) -> None:
        assert SolverMethod(2) is SolverMethod.DECOUPLED

    def test_member_behaves_as_int_in_comparisons(self) -> None:
        # Guards the solver's `method == 2` / `method in {1, 2}` branches.
        assert SolverMethod.CONSTRAINED not in {1, 2}
        assert SolverMethod.DECOUPLED in {1, 2}

    def test_invalid_int_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="not a valid SolverMethod"):
            SolverMethod(99)

    @pytest.mark.parametrize(
        ("as_int", "as_member"),
        [
            (1, SolverMethod.NORMAL),
            (2, SolverMethod.DECOUPLED),
            (3, SolverMethod.CONSTRAINED),
        ],
    )
    def test_enum_and_int_produce_identical_solution(
        self, as_int: int, as_member: SolverMethod
    ) -> None:
        kwargs = _solver_inputs(use_two_loops=True)

        int_result = g_solver_lstsq(
            **kwargs,
            method=as_int,
            use_loops=True,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )
        enum_result = g_solver_lstsq(
            **kwargs,
            method=as_member,
            use_loops=True,
            calculate_calibration_factor=False,
            percentile_clipping=100.0,
        )

        # gravity, residuals, gravity_var, drift, baseline, cal, mask
        for a, b in zip(int_result, enum_result, strict=True):
            if a is None or b is None:
                assert a is b
            else:
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_call_gsolve_lstsq_accepts_enum_member(self) -> None:
        obs = _obs_df()
        ref = _ref_df()

        result = call_gsolve_lstsq(
            obs=obs,
            ref_sites=ref,
            method=SolverMethod.DECOUPLED,
            use_loops=True,
            percentile_clipping=100.0,
        )

        assert isinstance(result, GSolveResults)
        assert result.params.method == SolverMethod.DECOUPLED


class TestSolverMethodFromValue:
    """`SolverMethod.from_value` parsing of read-back values."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (SolverMethod.CONSTRAINED, SolverMethod.CONSTRAINED),
            (2, SolverMethod.DECOUPLED),
            (2.0, SolverMethod.DECOUPLED),
            (np.int64(1), SolverMethod.NORMAL),
            (np.float64(3.0), SolverMethod.CONSTRAINED),
            ("2", SolverMethod.DECOUPLED),
            ("  2  ", SolverMethod.DECOUPLED),
            ("2.0", SolverMethod.DECOUPLED),
            ("DECOUPLED", SolverMethod.DECOUPLED),
            ("constrained", SolverMethod.CONSTRAINED),
        ],
    )
    def test_from_value_parses_known_forms(
        self, value: object, expected: SolverMethod
    ) -> None:
        result = SolverMethod.from_value(value)  # type: ignore[arg-type]
        assert result is expected

    def test_from_value_round_trips_to_int(self) -> None:
        for member in SolverMethod:
            assert SolverMethod.from_value(SolverMethod.to_int(member)) is (member)

    @pytest.mark.parametrize("value", [99, "99", 2.5, "nope", ""])
    def test_from_value_rejects_invalid(self, value: object) -> None:
        with pytest.raises(
            ValueError, match=r"invalid method|not an integer|not a valid"
        ):
            SolverMethod.from_value(value)  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [True, None, [1]])
    def test_from_value_rejects_wrong_type(self, value: object) -> None:
        with pytest.raises(TypeError):
            SolverMethod.from_value(value)  # type: ignore[arg-type]
