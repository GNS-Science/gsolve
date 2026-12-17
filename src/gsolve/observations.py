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

"""Classes for handling gravity observations and pre-processing."""

import copy
import pathlib
import warnings as _warnings
from collections.abc import Iterable, Sequence
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Self

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mplcursors
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.collections import LineCollection
from pydantic import field_validator

from gsolve.core._typing import (
    DatetimeScalar,
    FilePath,
    IfSheetExists,
    IfWorkbookExists,
    TimedeltaScalar,
)
from gsolve.core.data import (
    COMMON_FIELDS,
    DataFieldSpecification,
    GSolveParameters,
    GSolveTable,
    _concat_gsolvetable_dataframes_with_fill,
)
from gsolve.core.excel_io import write_excel_worksheet
from gsolve.core.plot_utils import set_datetime_secondary_axis
from gsolve.core.utils import (
    GSolveDataWarning,
    GSolveUserWarning,
    is_list_like,
    prepare_writable_df,
    to_naive_utc_datetime,
)
from gsolve.gsolve_algorithms import (
    SolverMethod,
    call_gsolve_calibration,
    call_gsolve_lstsq,
)
from gsolve.gsolve_outputs import GSolveResults
from gsolve.meter_conversion import MeterReadingConverter
from gsolve.sites import GravitySites, ReferenceGravity
from gsolve.tide.earth_tide import (
    EarthTideCorrectionProvider,
    LongmanTidalCorrection,
)
from gsolve.tide.ocean_load import OceanLoadCorrectionProvider

__all__ = [
    "GravityObservations",
    "GravityObservationsParameters",
]


class GravityObservationsParameters(GSolveParameters):
    """Pydantic model to hold parameters for pre-processing gravity observations.

    This class is not intended to be instantiated directly, but rather exists
    to store parameters in a consistent way.

    Attributes
    ----------
    timedelta_unit : pandas.Timedelta, default "1h"
        The time interval unit used in calculating survey time deltas. Set by calling
        ``GravityObservations.set_timedelta_unit()``
    fixed_time_datum : pandas.Timestamp or None, default is None
        The time datum used for calculating survey time deltas. If None, the use the
        datetime of the earliest observation in:

          - a given loop for computing the ``loop_tdelta` field
          - the survey for computing the ``survey_tdelta`` field
    earthtide_correction_method : str, default is ""
        The method used for earth tide correction. Set when earth tide corrections are
        applied.
    ocean_load_correction_method: str, default ""
        The method used for ocean load correction. Set when ocean load corrections are
        applied.
    """

    timedelta_unit: pd.Timedelta = pd.Timedelta("1h")
    fixed_time_datum: pd.Timestamp | None = None
    earthtide_correction_method: str = ""
    ocean_load_correction_method: str = ""

    @field_validator("timedelta_unit", mode="before")
    @classmethod
    def _coerce_timedelta_unit(cls, value: Any) -> pd.Timedelta:
        return pd.Timedelta(value)

    @field_validator("fixed_time_datum", mode="before")
    @classmethod
    def _coerce_fixed_time_datum(cls, value: Any) -> pd.Timestamp | None:
        if value is None or pd.isna(value):
            return None
        return to_naive_utc_datetime(value)

    def to_excel(
        self,
        fname: FilePath,
        sheet_name: str = "observation_parameters",
        *,
        if_workbook_exists: IfWorkbookExists = "append",
        if_sheet_exists: IfSheetExists = "replace",
        parameter_name_label: str = "parameter",
        parameter_value_label: str = "value",
        **kwargs,
    ) -> None:
        """Write parameters to an Excel file.

        Parameters
        ----------
        fname : FilePath
            The path to the Excel file.
        sheet_name : str, default "observation_parameters"
            The name of the worksheet to write the parameters to.
        if_workbook_exists : {"append", "replace", "error"}, default "append"
            What to do if the workbook/file already exists.
        if_sheet_exists : {"replace", "error", "new"}, default "replace"
            What to do if the worksheet already exists.
        parameter_name_label : str, default "parameter"
            The label for the parameter names.
        parameter_value_label : str, default "value"
            The label for the parameter values.
        kwargs : Any
            Additional keyword arguments passed to ``write_excel_worksheet``.

        See Also
        --------
        gsolve.core.excel_io.write_excel_worksheet : for full documentation
            of the ``if_workbook_exists`` and ``if_sheet_exists`` parameters.

        """
        params_ds = self.to_series(
            index_name=parameter_name_label, series_name=parameter_value_label
        )

        if isinstance(params_ds["timedelta_unit"], pd.Timedelta):
            params_ds["timedelta_unit"] = params_ds["timedelta_unit"].isoformat()

        if params_ds["fixed_time_datum"] is not None and not pd.isna(
            params_ds["fixed_time_datum"]
        ):
            params_ds["fixed_time_datum"] = "first"

        write_excel_worksheet(
            df=prepare_writable_df(
                df=params_ds.to_frame(), normalize_column_names=True
            ),
            excel_file=fname,
            sheet_name=sheet_name,
            if_workbook_exists=if_workbook_exists,
            if_sheet_exists=if_sheet_exists,
            **kwargs,
        )


class GravityObservations(GSolveTable):
    """
    Class to store and process gravity observations.

    The GravityObservations class is effectively a wrapper around a pandas DataFrame,
    that provides a mechanism for ensuring data integrity and additional functionality
    for handling gravity observations. These methods are sufficient to perform most
    tasks, however, users are free to manipulate the data attribute directly as
    needed, with the caveat that doing so bypasses data validation and integrity checks.

    In general users will not need to instantiate this class directly, but will instead
    use the from_excel() or from_dataframe() class methods to create an instance.

    Parameters
    ----------
    site_id : array_like
        Observation site identifier.
    datetime : array_like
        The observation datetime in a format parseable by ``pandas.to_datetime()``
        method. All datetimes will be converted to UTC with timezone information
        removed.
    meter_id : array_like
        Gravity meter identifier.
    meter_reading : array_like, optional
        Observed meter reading in meter units. At least one of ``meter_reading`` or
        ``meter_reading_mgal`` must be specified.
    meter_reading_mgal : array_like, optional
        Observed meter readings in mGal.  At least one of ``meter_reading`` or
        ``meter_reading_mgal`` must be specified.
    obs_id : array_like, optional
        Array-like object containing unique observation identifiers. If omitted,
        unique identifiers will be generated from the ``site_id`` and
        ``datetime`` fields.
    loop : array_like, optional
        Array-like object containing survey loop identifiers. If omitted,
        all observations will be assigned to loop '1'.
    active : array_like, optional
        Array-like object indicating whether an observation is 'active' (True) or
        inactive (False). Only 'active' observations will be included as a datapoints
        in network adjustment. All observations are considered active by default.
    timedelta_unit : TimedeltaConvertibleTypes, default "1h"
        Time interval unit for timedelta calculations. The default is '1h' (i.e. 1 hour),
        meaning 'survey time' is in decimal hours.
    fixed_time_datum : DatetimeScalar, optional
        The time datum used to compute survey time deltas. If None, then the datetime
        of the earliest observation will be used.
    **kwargs
        Additional keyword arguments can be used to specify additional fields to be
        included in the data DataFrame attribute. If any field defined in ``kwargs``
        match a 'known' field, then the associated ``DataFieldSpecification`` will be used
        to validate and coerce the data before it is added to the data DataFrame.

    Attributes
    ----------
    data : pandas.DataFrame
        DataFrame containing the gravity observations, gravity reductions and other
        derived information.
    params : GravityObservationsParameters
        A container class to store parameters related to reduction and pre-processing
        of gravity observations.
    _known_fields : dict[str, DataFieldSpecification]
        A dictionary of 'known' field names and their associated DataFieldSpecifications,
        which define the expected data type, default value, and other metadata for
        each field. If data are added using the set_column(name, value, ...),
        and 'name' is in _known_fields, the associated ``DataFieldSpecification``
        will be used to validate and coerce the data before it is added to the
        obj.data dataframe.

    """

    _known_fields: ClassVar[MappingProxyType[str, DataFieldSpecification]] = (
        MappingProxyType(
            {
                "site_id": COMMON_FIELDS["site_id"],
                "datetime": COMMON_FIELDS["datetime"],
                "meter_id": DataFieldSpecification(
                    "meter_id", str, "", True, legacy_name="meter"
                ),
                "loop": COMMON_FIELDS["loop"],
                "active": COMMON_FIELDS["active"],
                "meter_reading": DataFieldSpecification(
                    "meter_reading", float, np.nan, False, legacy_name="reading"
                ),
                "meter_reading_mgal": DataFieldSpecification(
                    "meter_reading_mgal", float, np.nan, False
                ),
                "loop_tdelta": DataFieldSpecification(
                    "loop_tdelta", float, np.nan, False
                ),
                "survey_tdelta": DataFieldSpecification(
                    "survey_tdelta", float, np.nan, False
                ),
                "calibration_factor": DataFieldSpecification(
                    "calibration_factor", float, 1.0, False
                ),
                "earth_tide_corr": DataFieldSpecification(
                    "earth_tide_corr", float, 0.0, False
                ),
                "ocean_load_corr": DataFieldSpecification(
                    "ocean_load_corr", float, 0.0, False
                ),
                "custom_corr": DataFieldSpecification("custom_corr", float, 0.0, False),
                "gravity_corr": DataFieldSpecification(
                    "gravity_corr", float, np.nan, False
                ),
                "meter_reading_converter_id": DataFieldSpecification(
                    "meter_reading_converter_id", str, "NA", False
                ),
            }
        )
    )
    _index_field: ClassVar[str] = "obs_id"
    _default_excel_sheet_name: ClassVar[tuple[str, ...]] = (
        "observations",
        "Survey Data",
    )

    data: pd.DataFrame
    params: GravityObservationsParameters

    def __init__(
        self,
        *,
        site_id: npt.ArrayLike,
        datetime: npt.ArrayLike,
        meter_id: npt.ArrayLike,
        meter_reading: npt.ArrayLike | None = None,
        meter_reading_mgal: npt.ArrayLike | None = None,
        obs_id: npt.ArrayLike | None = None,
        loop: npt.ArrayLike | None = None,
        active: npt.ArrayLike | None = None,
        timedelta_unit: TimedeltaScalar | None = "1h",
        fixed_time_datum: DatetimeScalar | None = None,
        **kwargs,
    ) -> None:

        self.params = GravityObservationsParameters(
            fixed_time_datum=fixed_time_datum, timedelta_unit=timedelta_unit
        )

        n_readings = -1
        if meter_reading is not None:
            n_readings = np.atleast_1d(np.asarray(meter_reading, dtype=float)).size
        elif meter_reading_mgal is not None:
            n_readings = np.atleast_1d(np.asarray(meter_reading_mgal, dtype=float)).size
        else:
            msg = "meter_reading or meter_reading_mgal must be specified"
            raise ValueError(msg)

        # Set initial empty dataframe with n rows
        # Ensures that subsequent set_column() calls will fail if attempt to add
        # array of different length

        self.data = pd.DataFrame(index=pd.RangeIndex(n_readings), data=None)
        self.set_column("site_id", site_id)
        self.set_column("datetime", datetime)
        self.set_column("meter_id", meter_id)
        self.set_column("loop", loop)
        self.set_column("active", active)
        self.set_column("meter_reading", meter_reading)
        self.set_column("meter_reading_mgal", meter_reading_mgal)

        for k in self.known_fields():
            if k not in self.data.columns:
                self.set_column(k, data=kwargs.pop(k, self._known_fields[k].default))

        # set any additional data passed via kwargs
        for k, v in kwargs.items():
            self.set_column(k, v)

        if obs_id is not None:
            if isinstance(obs_id, str):
                # assume it is a column name
                self.set_obs_id(obs_id, drop=obs_id == "obs_id")
            if not isinstance(obs_id, str):
                # assume it is a sequence of obs_id values``
                self.set_column("obs_id", obs_id, dtype=str)
                self.set_obs_id("obs_id")
        else:
            # set auto-generated obs_id
            self.set_obs_id()

        # check that either meter_reading or meter_reading_raw is present
        # cannot both be NaN
        has_nan_readings = (
            self.data.loc[:, ["meter_reading", "meter_reading_mgal"]].isna().all(axis=1)
        )
        if has_nan_readings.any():
            GSolveUserWarning().warn(
                "neither 'meter_reading' or 'meter_reading_mgal' present for "
                "1 or more records"
            )

        _ = self._data_ok(warn=True)
        self.set_tdelta()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"n_observations={self.data.shape[0]}, "
            f"n_loops={len(self.loop_ids)}, "
            f"obs_datetimes={self.starttime.isoformat()}_to_{self.endtime.isoformat()})"
        )

    def _default_index_generator(self) -> pd.Index:
        """Generate a default obs_id index from site_id and datetime.

        Returns
        -------
        pandas.Index
            Index of obs_id strings in the form '<site_id>.<timestamp>' with
            duplicates disambiguated by appending a 3-digit sequence.
        """
        tstamps = self.data["datetime"].apply(lambda t: int(t.timestamp())).astype(str)
        site_id_tstamp_labels = (
            self.data["site_id"].astype(str).str.cat(tstamps, sep=".")
        )
        new_idx = pd.Index(site_id_tstamp_labels, name=self._index_field, dtype=str)
        return self._index_deduplicator(new_idx)

    @staticmethod
    def _index_deduplicator(idx: pd.Index) -> pd.Index:
        """Deduplicate index by appending a 3-digit sequence number.

        Parameters
        ----------
        idx : Index
            The index to deduplicate.

        Returns
        -------
        Index
            A copy of ``idx`` with 3 digit sequence numbers appended.
        """
        suffix = (
            idx.to_series().groupby(level=0).cumcount().add(1).astype(str).str.zfill(3)
        ).to_list()
        new_idx = pd.Index(idx.astype(str).str.cat(suffix, sep="."))
        if idx.name is not None:
            new_idx.name = idx.name
        return new_idx

    def set_obs_id(
        self,
        idx: npt.ArrayLike | str | None = None,
        duplicated_obs_id: Literal["error", "keep", "rename"] = "rename",
        drop: bool = True,
    ) -> None:
        """Set obs_id as the index of the data DataFrame attribute.

        Warning:: This method will overwrite the existing index of obj.data.

        Parameters
        ----------
        idx : ArrayLike, str or None, default is None
            The obs_id values to set as the index of obj.data. Behaviour
            depends on the dtype of ``idx``. If ``idx`` is:

                - None : a default obs_id will be auto-generated
                    using the _default_index_generator() method.
                - str : ``idx`` is assumed to be the name of an existing column
                    in obj.data to be used to set as the index. Equivalent to
                    obj.data.set_index(idx). Note that the index will be renamed
                    to obs_id.
                - array-like : ``idx`` is assumed to be a sequence of obs_id
                  values to set as the index.

        duplicated_obs_id : {'error', 'keep', 'rename'}, default 'rename'
            The behaviour when duplicate obs_id values are found:

              - 'error' : raise a ValueError.
              - 'keep' : issue a warning and keep duplicate obs_id's as-is.
              - 'rename' : issue a warning and rename duplicate obs_id's by appending
                  a 3-digit sequence number.

        drop : bool, default True
            If obs_id is to be set from an existing column (i.e. where
            ``idx`` is a string), this flag indicates whether to drop that column
            from obj.data after.

        Raises
        ------
        ValueError
            If obs_id contains duplicate values and ``duplicated_obs_id`` is set to 'error'.
        TypeError
            If ``idx`` is not None, a string or an array-like of obs_id values.
        """
        if idx is None:
            # use autogenerated obs_id
            new_idx = self._default_index_generator()

        elif isinstance(idx, str):
            # assume it idx a column name, that will become obs_id
            new_idx = pd.Index(
                self.data[idx].astype(str).to_list(), name=self._index_field
            )
            if drop:
                self.data = self.data.drop(columns=idx)

        elif is_list_like(idx) and isinstance(idx, Iterable):
            # a sequence will converted to index
            new_idx = pd.Index([str(i) for i in idx], name=self._index_field, dtype=str)

        else:
            msg = f"invalid idx arg of type '{type(idx).__name__}'"
            raise TypeError(msg)

        if self._index_field in self.data.columns:
            msg_0 = (
                "refusing to create new index named 'obs_id' index when 'obs_id' "
                "already exists as a column in obj.data "
            )
            raise ValueError(msg_0)

        if new_idx.has_duplicates:
            dupes = new_idx[new_idx.duplicated().tolist()]
            msg = f"{len(dupes)} duplicated obs_id's : {dupes.unique().to_list()}"

            if duplicated_obs_id == "error":
                msg_0 = f"{msg}"
                raise ValueError(msg_0)

            warner = GSolveUserWarning()
            if duplicated_obs_id == "keep":
                warner.warn(f"keeping {msg}")
            elif duplicated_obs_id == "rename":
                warner.warn(f"renaming {msg}")
                new_idx = self._index_deduplicator(new_idx)

        self.data = self.data.set_index(new_idx)

    @property
    def loop_ids(self) -> list[str]:
        """Loop id's sorted by loop start time.

        Returns
        -------
        list of str

        Raises
        ------
        ValueError
            If 'loop' and/or 'datetime' columns are missing from obj.data.
        """
        if "loop" not in self.data.columns or "datetime" not in self.data.columns:
            msg = "'loop' and/or 'datetime' columns are missing"
            raise ValueError(msg)
        loops = self.data["loop"].unique().tolist()
        return sorted(
            loops,
            key=lambda x: self.data["datetime"].loc[self.data["loop"].eq(x)].min(),
        )

    @property
    def starttime(self) -> pd.Timestamp:
        """Earliest observation datetime.

        Returns
        -------
        pandas.Timestamp
        """
        return self.data["datetime"].min()

    @property
    def endtime(self) -> pd.Timestamp:
        """Latest observation datetime.

        Returns
        -------
        pandas.Timestamp
        """
        return self.data["datetime"].max()

    def timedelta_unit(self) -> pd.Timedelta:
        """Time interval unit used for calculating survey timedelta.

        Returns
        -------
        pandas.Timedelta

        """
        return self.params.timedelta_unit

    def set_timedelta_unit(
        self, unit: TimedeltaScalar, set_tdelta: bool = True
    ) -> None:
        """Set time interval unit used for calculating survey timedelta.

        Can be any valid argument for ``pandas.Timedelta()``. The default
        is '1h' (i.e. 1 hour), meaning survey time is in decimal hours.

        ..  warning::
            Setting a time_delta unit that is very small in conjunction
            with setting a 'distant' fixed_time_datum will lead to very
            large timedelta values being used in gsolve drift calculations.
            Results may then be incorrect due to floating point rounding
            errors.

        Parameters
        ----------
        unit : TimedeltaScalar
            The time interval unit to use.
        set_tdelta : bool, default=True
            Whether to update the timedelta values immediately.

        """
        self.params.timedelta_unit = unit
        if set_tdelta:
            self.set_tdelta()

    def fixed_time_datum(self) -> pd.Timestamp | None:
        """Return time datum used for calculating timedelta.

        Returns
        -------
        Timestamp or None
            None if no fixed time datum has been set.
        """
        return self.params.fixed_time_datum

    def set_fixed_time_datum(
        self, t: DatetimeScalar | None, set_tdelta: bool = True
    ) -> None:
        """
        Set time datum used for calculating loop and survey timedelta.

        Setting a fixed time datum will trigger both "survey_tdelta" and
        "loop_tdelta" to be calculated to use the new time datum. The tdelta fields
        will then be identical.

        By default, gSolve will use the earliest survey and/or loop
        observation as the time datum. The fixed_time_datum feature is
        provided for reproducibility purposes. Legacy gSolve versions used
        the J1900.00 epoch as the time datum.

        ..  warning::
            Care should be taken when setting fixed_time_datum.
            A fixed_time_datum that is far from the survey time range in conjunction
            with setting a small ``timedelta_unit`` will lead to very large time_delta
            values being used in gSolve network adjustment calculations. Results may
            then be incorrect due to floating point rounding errors.

            For example, using typical Unix Time standards (datum=1970-01-01, unit=sec)
            will produce incorrect results.

        Parameters
        ----------
        t : pandas.Timestamp or None
            The time datum to use.  If None then fixed time datum is
            removed and behaviour will revert to using earliest loop time datum.

        Raises
        ------
        TypeError
            If ``t`` is specified, but is not interpretable as a ``pandas.Timestamp``.
        """
        self.params.fixed_time_datum = t
        if set_tdelta:
            self.set_tdelta()

    def apply_dial_to_mgal(
        self,
        converter: MeterReadingConverter,
        *,
        check_meter_id: bool = True,
        check_datetime: bool = True,
        set_converter_id_column: bool = True,
        input_column_name: str = "meter_reading",
        output_column_name: str = "meter_reading_mgal",
    ) -> None:
        """Apply dial to mgal conversion to observed "meter_reading".

        Parameters
        ----------
        converter : MeterReadingConverter
            The meter reading converter object.
        check_meter_id : bool, default=True
            Only convert readings where "meter_id" matches the converter
            "meter_id".  If False, ignore "meter_id"  and convert all
            observations.
        check_datetime : bool, default=True
            Only convert readings where observation datetime falls within
            the valid the converter date range.  If False, ignore
            "datetime" and convert all readings.
        set_converter_id_column: bool, default=True
            If True set the "meter_reading_converter_id" column to the
            ``converter_id`` from the ``MeterReadingConverter`` object.
        input_column_name : str, default='meter_reading'
            The columns holding gravity readings to convert.
        output_column_name : str, default='meter_reading_mgal'
            The column to store the converted readings.
        """
        vals = converter.convert_readings(
            readings=self.data[input_column_name],
            meter_id=self.data["meter_id"].to_list() if check_meter_id else None,
            date_time=self.data["datetime"].to_list() if check_datetime else None,
        )
        m = np.isnan(vals)

        if set_converter_id_column:
            self.data.loc[~m, "meter_reading_converter_id"] = converter.converter_id()
        self.data.loc[~m, output_column_name] = vals[~m]

    def apply_earth_tide_correction(
        self,
        sites: GravitySites,
        tide_corrector: EarthTideCorrectionProvider | None = None,
        column_name: str = "earth_tide_corr",
        **kwargs,
    ) -> None:
        """
        Compute earth tide correction and store in column ``column_name``.

        Parameters
        ----------
        sites : GravitySites
            GravitySites object providing latitude, longitude and
            height_ellipsoidal for each site.
        tide_corrector : TideCorrectionProvider, optional
            A ``TideCorrectionProvider`` object to use. If not specified, then a
            ``LongmanTidalCorrection`` object with default parameters will be used.
        column_name : str, default='earth_tide_corr'
            The column name to store the earth tide correction.
        kwargs : dict
            Additional keyword arguments passed to the provider's tidal_correction()
            method.

        See Also
        --------
        gsolve.tide.earth_tide.LongmanTidalCorrection : Longman tidal correction class.
        gsolve.tide.earth_tide.gravimetric_factor : Calculate amplification factor
            from Love numbers
        """
        ids = self.data["site_id"].to_list()
        if tide_corrector is None:
            tide_corrector = LongmanTidalCorrection()

        et_corr = tide_corrector.tidal_correction(
            lat=sites.data.loc[ids, "latitude"].to_numpy(),
            lon=sites.data.loc[ids, "longitude"].to_numpy(),
            elev=sites.data.loc[ids, "height_ellipsoidal"].to_numpy(),
            date_time=self.data["datetime"],
            site_id=self.data["site_id"],
            **kwargs,
        )
        self.set_column(column_name, et_corr)
        self.params.earthtide_correction_method = tide_corrector.identifier(**kwargs)

    def apply_ocean_load_correction(
        self,
        corrector: OceanLoadCorrectionProvider,
        column_name: str = "ocean_load_corr",
        if_not_matched: Literal["error", "warn"] = "error",
        **kwargs,
    ) -> None:
        """
        Get ocean loading corrections and store in column ``column_name``.

        This method calls the ocean_load_correction() method of the provided
        ``corrector`` object to retrieve ocean loading corrections for
        each observation. Ocean load corrections will typically have been pre-computed
        in some Third Party software such as Quick Tide Pro.

        Parameters
        ----------
        corrector : OceanLoadCorrectionProvider
            An object providing ocean loading corrections.
        sites : GravitySites, optional
            GravitySites object providing latitude, longitude and height. Only required
            if the ``corrector`` requires site location parameters.
        column_name : str, default='ocean_load_corr'
            The column name to store the ocean loading correction.
        if_not_matched : {'error', 'warn'}, default 'error'
            Behaviour when an observation cannot be matched with the corrections
            provided by the ``corrector``. E.g. for the timeseries based
            corrector ``QuickTideTimeSeries``, if datetimes are outside the range of
            the time series. Options are:

                - 'error' : raise a ValueError.
                - 'warn' : issue a warning, and set unmatched observations to NaN.

        kwargs : dict
            Additional keyword arguments passed to the provider's
            ocean_load_correction() method.

        Raises
        ------
        TypeError
            If ``corrector`` does not implement the ``OceanLoadCorrectionProvider`` protocol.
        """
        if not isinstance(corrector, OceanLoadCorrectionProvider):
            msg = "ocean_load_corrector must implement OceanLoadCorrectionProvider protocol"
            raise TypeError(msg)

        corrections = corrector.ocean_load_correction(
            site_id=self.data["site_id"],
            date_time=self.data["datetime"],
            if_not_matched=if_not_matched,
            **kwargs,
        )
        self.set_column(label=column_name, data=corrections)
        self.params.ocean_load_correction_method = corrector.identifier()

    def set_calibration_factor(
        self,
        calibration_factor: float = 1.0,
        meter_id: str | None = None,
    ) -> None:
        """
        Set gravity meter calibration factor.

        Parameters
        ----------
        calibration_factor : float or array_like
            The gravity meter calibration factor. Default is 1.0.
        meter_id : str, default None
            Set ``calibration_factor`` for specified ``meter_id`` only. If data
            contains multiple gravity meters, ``meter_id`` must be specified.

        Raises
        ------
        ValueError
            If data contains multiple gravity meter_id's and ``meter_id`` is None.
            When specified ``meter_id`` is not in data.

        """
        c_label: str = "calibration_factor"
        if meter_id is None:
            m = self.data["meter_id"].to_numpy()
            if not (m[0] == m).all():
                msg = "Multiple gravity meters found in data, must specify ``meter_id``"
                raise ValueError(msg)

        if meter_id is None:
            self.set_column(c_label, float(calibration_factor))
        else:
            if meter_id not in self.data["meter_id"].to_list():
                msg_0 = f"meter_id '{meter_id}' not found in data"
                raise ValueError(msg_0)
            if c_label not in self.data.columns:
                self.set_column(
                    c_label,
                    self._known_fields["calibration_factor"].default,
                )
            this_meter: list[bool] = self.data["meter_id"].eq(meter_id).to_list()
            self.data.loc[this_meter, c_label] = float(calibration_factor)

    def calculate_tide_corrected_gravity(self) -> None:
        """Calculate corrected gravity values and assign to column 'gravity_corr'."""
        reading = self.data["meter_reading_mgal"]
        calibration_factor = self.data.get("calibration_factor", 1.0)
        etide_corr = self.data.get("earth_tide_corr", 0.0)
        otide_corr = self.data.get("ocean_load_corr", 0.0)
        custom_corr = self.data.get("custom_corr", 0.0)

        gcorr = reading * calibration_factor + etide_corr + otide_corr + custom_corr
        self.set_column("gravity_corr", gcorr)

    def set_tdelta(self) -> None:
        """Calculate time delta for survey and loop observations.

        Columns "survey_tdelta" and "loop_tdelta" are added and/or updated.
        The default "fixed_time_datum" is None, meaning that for:

            - "survey_tdelta" the datum is the earliest observation (i.e self.starttime),
            - "loop_tdelta" the datum is the earliest observation in each loop.

        The default can be overridden by calling set_fixed_time_datum(), in which case
        both "survey_tdelta" and "loop_tdelta" will use the same fixed_time_datum.

        See Also
        --------
        fixed_time_datum : Get the fixed time datum used for timedelta calculations.
        set_fixed_time_datum : Set the fixed time datum used for timedelta calculations.

        """
        datetime_col = "datetime"
        surv_tdelta_col = "survey_tdelta"
        loop_tdelta_col = "loop_tdelta"

        # set survey tdelta's
        t0 = self.params.fixed_time_datum
        if t0 is None:
            t0 = self.starttime
        td_unit_seconds = self.params.timedelta_unit.total_seconds()

        td: pd.Series = (
            (self.data[datetime_col] - t0).dt.total_seconds().div(td_unit_seconds)
        )
        self.set_column(surv_tdelta_col, td)

        # set loop tdelta's
        if self.params.fixed_time_datum is not None:
            self.set_column(loop_tdelta_col, td)
        else:
            temp_col = self.data[loop_tdelta_col].copy()
            for l in self.loop_ids:
                this_loop = self.data["loop"].eq(l)
                date_times = self.data.loc[this_loop, datetime_col]
                td = (
                    (date_times - date_times.min())
                    .dt.total_seconds()
                    .div(td_unit_seconds)
                )
                temp_col[this_loop] = td.to_numpy()
            self.set_column(loop_tdelta_col, temp_col)

    def activate(
        self,
        obs_id: str | Iterable[str] | None = None,
        site_id: str | Iterable[str] | None = None,
        loop: str | Iterable[str] | None = None,
    ) -> None:
        """
        Set the "active" flag/field to True for specified observations.

        The "active" flag controls which observations are included in a
        gsolve network adjustment.  Observations are set as
        active==True, unless explicitly. This method allows for the reactivation
        of observations that were set as inactive in the input data or by calling the
        deactivate method.

        Parameters
        ----------
        obs_id : str or array_like, optional
            The ``obs_id`` of the observations to activate.
        site_id : str or array_like, optional
            The ``site_id`` of the observations to activate.
        loop : str or array_like, optional
            The ``loop`` of the observations to activate.

        See Also
        --------
        deactivate : equivalent function to deactivate observations.
        """
        self._activate_deactivate(True, obs_id, site_id, loop)

    def deactivate(
        self,
        obs_id: str | Iterable[str] | None = None,
        site_id: str | Iterable[str] | None = None,
        loop: str | Iterable[str] | None = None,
    ) -> None:
        """
        Set the "active" flag/field to False for specified observations.

        Deactivated observations are not included in gsolve solutions.

        Parameters
        ----------
        obs_id : str or array_like, optional
            The ``obs_id`` of the observations to deactivate.
        site_id : str or array_like, optional
            The ``site_id`` of the observations to deactivate.
        loop : str or array_like, optional
            The ``loop`` of the observations to deactivate.

        See Also
        --------
        activate : Activate observations
        """
        self._activate_deactivate(False, obs_id, site_id, loop)

    def _activate_deactivate(
        self,
        flag: bool,
        obs_id: str | Iterable[str] | None = None,
        site_id: str | Iterable[str] | None = None,
        loop: str | Iterable[str] | None = None,
    ) -> None:
        """
        Activate or deactivate observations.

        Use the activate and deactivate methods rather than calling
        this method directly.

        Parameters
        ----------
        flag : bool
            The value to set the "active" field to.  True for activate,
            False for deactivate.
        obs_id : str or array_like, optional
            The ``obs_id`` of the observations to deactivate.
        site_id : str or array_like, optional
            The ``site_id`` of the observations to deactivate.
        loop : str or array_like, optional
            The ``loop`` of the observations to deactivate.

        Raises
        ------
        ValueError
            If any specified ``obs_id``, ``site_id`` or ``loop`` values are not found in the data.
        """

        def _parse_inputs(o: str | Iterable[str] | None) -> list[str]:
            if o is None:
                return []
            if isinstance(o, str):
                return [o]
            if isinstance(o, Iterable):
                return [str(oi) for oi in o]
            msg = f"invalid input of type '{type(o).__name__}'"
            raise TypeError(msg)

        # parse all args first to check for errors before modifying data
        obs_id = _parse_inputs(obs_id)
        site_id = _parse_inputs(site_id)
        loop = _parse_inputs(loop)

        if obs_id:
            missing = [oi for oi in obs_id if oi not in self.data.index.to_list()]
            if missing:
                msg = f"obs_id's '{missing}' not found in data"
                raise ValueError(msg)

        if site_id:
            missing = [s for s in site_id if s not in self.data["site_id"].to_list()]
            if missing:
                msg_0 = f"site_id's '{missing}' not found in data"
                raise ValueError(msg_0)

            obs_id += self.data.loc[self.data["site_id"].isin(site_id)].index.to_list()

        if loop:
            missing = [li for li in loop if li not in self.loop_ids]
            if missing:
                msg_1 = f"loop's '{missing}' not found in data"
                raise ValueError(msg_1)

            obs_id += self.data.loc[self.data["loop"].isin(loop)].index.to_list()

        if obs_id:
            self.data.loc[list(set(obs_id)), "active"] = flag

    def _get_writable_df(
        self,
        *,
        normalize_column_names: bool = True,
        expand_datetime: str | None = "datetime",
        drop_datetime: bool = False,
        bool_to_int: bool = True,
        include_unknown_fields: bool | Sequence[str] = True,
        active_only: bool = False,
    ) -> pd.DataFrame:
        """Return a DataFrame suitable for writing to an excel or csv file.

        Returns
        -------
        Dataframe
        """
        cols = [c for c in self.known_fields() if c in self.data.columns]
        if include_unknown_fields:
            if include_unknown_fields is True:
                cols.extend(c for c in self.data.columns if c not in cols)
            elif is_list_like(include_unknown_fields):
                bad_fields = [
                    c for c in include_unknown_fields if c not in self.data.columns
                ]
                if bad_fields:
                    msg = (
                        "invalid 'include_unknown_fields' arg: "
                        f"{bad_fields} not found in data"
                    )
                    raise ValueError(msg)
                cols.extend(c for c in include_unknown_fields if c not in cols)

        if active_only:
            idx = self.data.loc[self.data["active"]].index
        else:
            idx = self.data.index

        return prepare_writable_df(
            self.data.loc[idx, cols],
            normalize_column_names=normalize_column_names,
            expand_datetime=expand_datetime,
            drop_datetime=drop_datetime,
            bool_to_int=bool_to_int,
        )

    def write_to_csv(
        self,
        fname: FilePath,
        *,
        normalize_column_names: bool = True,
        expand_datetime: str | None = "datetime",
        drop_datetime: bool = False,
        bool_to_int: bool = True,
        include_unknown_fields: bool | Sequence[str] = True,
        active_only: bool = False,
        **kwargs,
    ) -> None:
        """Write data to a csv file."""
        self._get_writable_df(
            normalize_column_names=normalize_column_names,
            expand_datetime=expand_datetime,
            drop_datetime=drop_datetime,
            bool_to_int=bool_to_int,
            include_unknown_fields=include_unknown_fields,
            active_only=active_only,
        ).to_csv(fname, header=True, **kwargs)

    def to_excel(
        self,
        fname: FilePath,
        *,
        sheet_name: str | None = None,
        params_sheet_name: str | None = None,
        normalize_column_names: bool = True,
        expand_datetime: str | None = "datetime",
        drop_datetime: bool = False,
        bool_to_int: bool = True,
        include_unknown_fields: bool | Sequence[str] = True,
        active_only: bool = False,
        if_workbook_exists: IfWorkbookExists = "error",
        if_sheet_exists: IfSheetExists = "error",
        **kwargs,
    ) -> None:
        """Write data to an excel file."""
        if sheet_name is None:
            if isinstance(self._default_excel_sheet_name, str):
                sheet_name = self._default_excel_sheet_name
            else:
                sheet_name = self._default_excel_sheet_name[0]
        if params_sheet_name is None:
            params_sheet_name = f"{sheet_name}_parameters"

        kwargs["header"] = kwargs.get("header", True)
        kwargs["index"] = kwargs.get("index", True)

        write_excel_worksheet(
            self._get_writable_df(
                normalize_column_names=normalize_column_names,
                expand_datetime=expand_datetime,
                drop_datetime=drop_datetime,
                bool_to_int=bool_to_int,
                include_unknown_fields=include_unknown_fields,
                active_only=active_only,
            ),
            excel_file=fname,
            sheet_name=sheet_name,
            if_workbook_exists=if_workbook_exists,
            if_sheet_exists=if_sheet_exists,
            **kwargs,
        )
        self.params().to_excel(
            fname,
            sheet_name=params_sheet_name,
            if_workbook_exists="append",
            if_sheet_exists=if_sheet_exists,
        )

    def plot_observed_data(
        self,
        loop: str | int,
        *,
        x_column: str = "datetime",
        y_column: str = "meter_reading_mgal",
        savefilename: FilePath | None = None,
        figsize: tuple[float, float] = (12, 8),
        ax: plt.Axes | None = None,
        show: bool = True,
        show_data_labels: bool = True,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Plot observed data.

        Parameters
        ----------
        loop : str or int
            The loop to plot. Use ``loop='all'`` to plot all data, ignoring loops.
        x_column : str, default='datetime'
            The 'x' data column to plot.
        y_column : str, default='meter_reading_mgal'
            The 'y' data column to plot.
        savefilename : FilePath, default=None
            If not None, save the plot to ``savefilename``.
        figsize : tuple, default=(12, 8)
            The pyplot figure size.
        ax : matplotlib.axes.Axes, optional
            If provided, the plot will be drawn on this axes. Otherwise, a new figure
            and axes will be created.
        show : bool, default=True
            Whether to call fig.show() to display the plot. If False, the figure
            will be created but not displayed.  This can be useful when calling this method
            from a non-interactive environment, or when further modifying the figure before
            displaying or saving it.
        show_data_labels : bool, default=True
            Show data label popout when mouse pointer hovers on a plotted point.
        kwargs : dict
            Optional keyword arguments passed directly to matplotlib.pyplot.plot().

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object containing the plot.
        ax : matplotlib.axes.Axes
            The axes object in which the plot is drawn.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        elif isinstance(ax, plt.Axes):
            fig = ax.figure.get_figure(root=True)
        else:
            msg = f"invalid ax arg of type '{type(ax).__name__}'"
            raise TypeError(msg)

        if loop == "all":
            df = self.data
            y_data = self.data.loc[:, y_column]
            x_data = self.data.loc[:, x_column]
        else:
            loop = self._known_fields["loop"].dtype(loop)
            if loop not in self.loop_ids:
                msg = f"loop '{loop}' not found in data"
                raise ValueError(msg)
            this_loop = self.data["loop"].eq(loop)
            df = self.data.loc[this_loop]

        y_data = df.loc[:, y_column]
        x_data = df.loc[:, x_column]
        idx = df.index

        kwargs.setdefault("marker", "x")
        kwargs.setdefault("linestyle", "-")
        kwargs_line = {k: w for k, w in kwargs.items() if k != "marker"}
        kwargs_scatter = {k: w for k, w in kwargs.items() if k != "linestyle"}

        ax.plot(x_data, y_data, **kwargs_line)
        points = ax.scatter(x_data, y_data, **kwargs_scatter)

        if x_column == "datetime":
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%m-%Y %H:%M:%S"))
            ax.set_xlabel("UTC Datetime")
            for label in ax.get_xticklabels(which="major"):
                label.set(rotation=20, horizontalalignment="right")
        else:
            ax.set_xlabel(x_column)

        ax.set_title(f"Plot of the observed data for loop {loop}.")
        ax.set_ylabel("mGal")
        plt.tight_layout()

        if show_data_labels:
            cursor = mplcursors.cursor(points, hover=2)

            @cursor.connect("add")
            def on_add(sel):
                i = round(sel.index)
                site_id, site_dt = df.loc[idx[i], ["site_id", "datetime"]]
                sel.annotation.set_text(f"{site_id}@{site_dt}")

        if savefilename is not None:
            fout = pathlib.Path(savefilename)
            fout = fout.parent / f"{fout.stem}_loop_{loop}{fout.suffix}"
            plt.savefig(fout, dpi=300)

        if show:
            fig.show()
        return fig, ax

    def _make_network(self, sites: GravitySites) -> tuple[pd.DataFrame, pd.Series]:
        station_order = (
            self.data.assign(
                group=self.data["site_id"].ne(self.data["site_id"].shift()).cumsum()
            )
            .groupby(by="group")
            .first()
            .reset_index(drop=True)
            .loc[:, ["site_id", "loop"]]
        )

        # merge with 'site' object to get location information
        network_df = station_order.merge(sites.data, on="site_id", how="inner").loc[
            :, ["site_id", "loop", "latitude", "longitude"]
        ]
        station_occupations = network_df.site_id.value_counts()

        return network_df, station_occupations

    def plot_network_map(
        self,
        sites: GravitySites,
        *,
        savefilename: FilePath | None = None,
        figsize: tuple[float, float] = (10, 10),
        marker_scale_factor: float = 25,
        plot_stn_labels: bool = False,
        ax: plt.Axes | None = None,
        show: bool = True,
        show_site_ids: bool = True,
        **kwargs,
    ) -> tuple[plt.Figure, plt.Axes]:
        """
        Plot network map showing connections between stations.

        Station markers are scaled according to the number of occupations.

        Parameters
        ----------
        sites : GravitySites
            Object providing site location data..
        savefilename : str or PathLike, optional
            If specified, save the figure to file.
        figsize : tuple, default=(10, 10)
            The pyplot figure size.
        marker_scale_factor: float, default=25
            Scale marker size by this value.
        plot_stn_labels: bool, default=False
            Plot station name next to station points.
        ax : matplotlib.axes.Axes, optional
            If provided, the plot will be drawn on this axes. Otherwise, a new figure
            and axes will be created.
        show : bool, default=True
            Whether to call fig.show() to display the plot. If False, the figure
            will be created but not displayed.
        show_site_ids : bool, default=True
            Show site_id as a popout when mouse pointer hovers on a plotted point.
            Only works with interactive plot backends.
        kwargs : dict
            Optional keyword arguments passed directly to matplotlib.pyplot.plot().

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object containing the plot.
        ax : matplotlib.axes.Axes
            The axes object in which the plot is drawn.

        """
        if "marker" not in kwargs:
            kwargs["marker"] = "o"

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        elif isinstance(ax, plt.Axes):
            fig = ax.figure.get_figure(root=True)
        else:
            msg = f"invalid ax arg of type '{type(ax).__name__}'"
            raise TypeError(msg)

        network_df, station_occupations = self._make_network(sites)

        loop_lines = []
        loop_ids = []
        for i, loop_df in network_df.groupby("loop"):
            loop_ids.append(i)
            loop_lines.append(loop_df.loc[:, ["longitude", "latitude"]].to_numpy())
        n_loop = len(loop_ids)
        cmap_src = "tab20" if n_loop <= 20 else "rainbow"
        loop_cmap = plt.get_cmap(name=cmap_src, lut=len(loop_ids))
        lc = LineCollection(
            loop_lines,
            colors=loop_cmap(range(len(loop_ids))),
            label="loop_id",
        )
        loops_plot = ax.add_collection(lc)

        sites_plot = ax.scatter(
            x=sites.data.longitude.to_numpy(),
            y=sites.data.latitude.to_numpy(),
            s=station_occupations * marker_scale_factor,
            marker="o",
            edgecolors=["black" if t else "gray" for t in sites.data["gsolve_tie"]],
            facecolors="none",
            zorder=2.0,
        )

        if plot_stn_labels:
            for long, lat, site in zip(
                sites.data.longitude,
                sites.data.latitude,
                sites.data.index,
                strict=False,
            ):
                ax.text(long, lat, site, ha="left", va="bottom")

        ax.set_aspect(1)
        ax.set_xlabel("longitude")
        ax.set_ylabel("latitude")
        ax.set_title("Survey network")
        ax.legend(loc="best")

        if show_site_ids:
            cursor = mplcursors.cursor([sites_plot, loops_plot], hover=2)

            @cursor.connect("add")
            def on_add(sel):
                if not isinstance(sel.artist, LineCollection):
                    i = round(sel.index)
                    site_id = sites.data.index[i]
                    annotation_txt = f"{site_id}"
                    if sites.data.loc[site_id, "gsolve_tie"]:
                        annotation_txt = annotation_txt + " (reference)"
                    sel.annotation.set_text(annotation_txt)
                else:
                    i = round(sel.index[0])
                    annotation_txt = f"loop {loop_ids[i]}"
                    sel.annotation.set_text(annotation_txt)

        if savefilename is not None:
            fout = pathlib.Path(savefilename)
            fout = fout.parent / f"{fout.stem}{fout.suffix}"
            plt.savefig(fout, dpi=300)

        if show:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", category=UserWarning)
                _ = fig.show()

        return fig, ax

    def plot_site_visits(
        self,
        loop: Any,
        ax: plt.Axes | None = None,
    ) -> None:
        """
        Plot the order of station visits for each loop.

        Parameters
        ----------
        loop : str
            Loop to plot.

        """
        loop = str(loop)
        loop_df = self.data.loc[self.data["loop"].eq(loop)].copy()

        site_id_to_int = {v: k for k, v in enumerate(loop_df["site_id"].unique())}
        loop_df = loop_df.assign(site_id_n=loop_df["site_id"].map(site_id_to_int))

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.figure.get_figure(root=True)

        _ = plt.plot(
            loop_df["loop_tdelta"],
            loop_df["site_id_n"],
            marker="x",
            markerfacecolor=None,
        )
        _ = ax.set_yticks(
            ticks=list(site_id_to_int.values()), labels=list(site_id_to_int.keys())
        )
        t0: pd.Timestamp = loop_df.loc[
            loop_df["loop_tdelta"].idxmin(), "datetime"
        ].to_pydatetime()

        set_datetime_secondary_axis(ax, t0)

        return fig, ax

    def loop_summary(self) -> pd.DataFrame:
        """Return a summary of the observations by loop."""
        from gsolve.core._summary_functions import (  # ruff: ignore[import-outside-top-level]
            duration_hr,
            endtime_utc,
            n_sites,
            starttime_utc,
        )

        agg_dict = {
            "site_id": n_sites,
            "datetime": [starttime_utc, endtime_utc, duration_hr],
        }
        return self.data.groupby("loop").agg(agg_dict).droplevel(0, axis=1)

    def site_summary(self, data_col: str | None = None) -> pd.DataFrame:
        """Return summary statistics of observations by site.

        Parameters
        ----------
        data_col : str | None, optional
            The data column to summarize. If None, then use gravity_corr if
            this column has been set else fallback to meter_reading_mgal.

        Returns
        -------
        DataFrame
            Summary statistics of observations by site.
        """
        from gsolve.core._summary_functions import (  # ruff: ignore[import-outside-top-level]
            in_loops,
            n,
            n_inactive,
            range_ugal,
            stdev_ugal,
        )

        agg_dict: dict[str, Any] = {"active": [n, n_inactive]}

        if data_col is None:
            if (
                "gravity_corr" in self.data.columns
                and self.data["gravity_corr"].notna().all()
            ):
                data_col = "gravity_corr"
            elif (
                "meter_reading_mgal" in self.data.columns
                and self.data["meter_reading_mgal"].notna().all()
            ):
                data_col = "meter_reading_mgal"
            else:
                msg = (
                    "Cannot compute summary statistics: Columns 'gravity_corr' "
                    "and/or 'meter_reading_mgal' are missing or contain null values."
                )
                raise ValueError(msg)

        if data_col not in self.data.columns:
            msg_0 = f"Data column '{data_col}' not found in data"
            raise ValueError(msg_0)

        agg_dict[data_col] = ["median", "mean", stdev_ugal, range_ugal]
        agg_dict["loop"] = in_loops

        return (
            self.data.groupby("site_id")
            .agg(agg_dict)
            .droplevel(0, axis=1)
            .rename_axis(data_col, axis=1)
        )

    def check_data(self, warn: bool = True) -> bool:
        """Check the data for errors.

        Parameters
        ----------
        warn : bool, default=True
            If True, print warnings.

        Returns
        -------
        bool
            True if data is OK, False otherwise.
        """
        warner = GSolveDataWarning(prefix=f"{type(self).__name__} error", show=warn)
        for c in self.required_fields():
            if c not in self.data.columns:
                warner(f"missing required input column '{c}'")
            elif self.data[c].isna().any() or self.data[c].eq("").any():
                warner(f"null data found in input column '{c}'")
            # elif self._known_fields[c]:
            #     if self.data[c].eq(0).any():
            #         warner(f"zero values found in input column '{c}'")
        if "active" not in self.data.columns:
            warner("'active' column not found in data")
        elif not self.data["active"].any():
            warner("all observations are inactive")

        calculated_cols = [
            "loop_tdelta",
            "survey_tdelta",
            "meter_reading_mgal",
            "calibration_factor",
            "gravity_corr",
            "earth_tide_corr",
        ]

        for c in calculated_cols:
            if c not in self.data.columns:
                warner(f"missing required derived/calculated field '{c}'")
            elif self.data[c].isna().any() or self.data[c].eq("").any():
                warner(f"null data found required derived/calculated field  '{c}'")

        other_cols = ["ocean_load_corr", "custom_corr"]
        for c in other_cols:
            if c in self.data.columns and (
                self.data[c].isna().any() or self.data[c].eq("").any()
            ):
                warner(f"null data found in optional column '{c}'")

        if self.data.index.duplicated().any():
            warner(f"{self.data.index.name} has duplicates")

        if "loop" in self.data.columns and "meter_id" in self.data.columns:
            for l in self.loop_ids:
                # m = self.data.loc[self.data["loop"].eq(l)].to_numpy()
                m = self.data.loc[self.data["loop"].eq(l), "meter_id"].to_numpy()
                if not (m.shape[0] == 0 or (m[0] == m).all()):
                    warner(f"Multiple gravity meters found in loop '{l}'")

        warner.final_msg()
        return warner.count == 0

    def merge(
        self,
        other: Self,
        *,
        if_duplicate_loops: Literal["error", "keep", "drop", "rename"] = "error",
        if_duplicate_obs_ids: Literal[
            "error", "drop", "rename", "regenerate"
        ] = "error",
    ) -> Self:
        """Merge GravityObservations objects.

        Returns a new instance containing copies of the input data.
        Non-data attributes of the new object (e.g. timedelta_unit) are set
        from the calling object.

        Parameters
        ----------
        other : GravityObservations
            The``GravityObservations`` to be merged.
        if_duplicate_loops : {'error', 'keep', 'drop', 'rename'}, default is 'error'
            How to handle situations where duplicate 'loop' identifiers are exist in
            ``other``:

                - 'error' : raise a ValueError
                - 'keep' : duplicates are unchanged
                - 'drop' : drop duplicate data from ``other`` prior to merging
                - 'rename' : rename the duplicate loops by adding suffix '_merged'.

        if_duplicate_obs_ids : {'error', 'drop', 'rename', 'regenerate'}, default is 'error'
            How to handle situations where duplicate 'obs_id' values exist in ``other``

                - 'error' : raise a ValueError.
                - 'drop' : drop duplicate data from ``other`` prior to merging.
                - 'rename' : rename the duplicate obs_id's by adding suffix '_merged'
                - 'regenerate' : generate new obs_id's for all data in the
                  merged object.

        Returns
        -------
        GravityObservations
            The new GravityObservations object.

        """
        warner = GSolveUserWarning()
        if not isinstance(other, type(self)):
            msg = (
                f"invalid type for other: "
                f"expected {type(self).__name__}, got {type(other)}"
            )
            raise TypeError(msg)

        duplicated_loops_options = ("error", "keep", "drop", "rename")
        if if_duplicate_loops not in duplicated_loops_options:
            msg_0 = (
                f"invalid if_duplicate_loops arg '{if_duplicate_loops}', "
                f"must be one of {duplicated_loops_options}"
            )
            raise ValueError(msg_0)

        duplicated_obs_ids_options = ("error", "drop", "rename", "regenerate")
        if if_duplicate_obs_ids not in duplicated_obs_ids_options:
            msg_1 = (
                f"invalid if_duplicate_obs_ids arg {if_duplicate_obs_ids},"
                f"must be one of {duplicated_obs_ids_options}"
            )
            raise ValueError(msg_1)

        other = other.copy()

        # check that loops are unique
        duplicated_loops = [l for l in other.loop_ids if l in self.loop_ids]
        rename_suffix = "merged"

        if duplicated_loops:
            msg = (
                f"{len(duplicated_loops)} duplicate loop ids found in merge target: "
                f"{duplicated_loops}"
            )

            if if_duplicate_loops == "error":
                raise ValueError(msg)

            if if_duplicate_loops == "keep":
                warner.warn(f"keeping {msg}")

            elif if_duplicate_loops == "drop":
                warner.warn(f"dropping {msg}")
                m = ~other.data["loop"].isin(duplicated_loops)
                other.data = other.data.loc[m, :]

            elif if_duplicate_loops == "rename":
                warner.warn(f"{msg}: adding suffix '{rename_suffix}' to loop id's")
                for l in duplicated_loops:
                    m = other.data["loop"].eq(l)
                    other.data.loc[m, "loop"] += f"_{rename_suffix}"

        # check that obs_id are unique
        regen_obs_ids = False
        is_duplicated_obs_id = other.data.index.isin(self.data.index)
        if is_duplicated_obs_id.any():
            msg = f"{is_duplicated_obs_id.sum()} duplicate obs_id's found in other"

            if if_duplicate_obs_ids == "error":
                raise ValueError(msg)

            if if_duplicate_obs_ids == "drop":
                warner.warn(f"dropping {msg}")
                other.data = other.data.loc[~is_duplicated_obs_id, :]

            elif if_duplicate_obs_ids == "rename":
                warner.warn(f"adding suffix '{rename_suffix}' to {msg}")
                rename_dict = {
                    i: f"{i}_{rename_suffix}"
                    for i in other.data.index[is_duplicated_obs_id]
                }
                other.data = other.data.rename(index=rename_dict)

            if if_duplicate_obs_ids == "regenerate":
                warner.warn(f"{msg}: will regenerate 'obs_id for all data")
                # defer regeneration until after concat
                regen_obs_ids = True

        combined_df = _concat_gsolvetable_dataframes_with_fill(
            self.data, other.data, known_fields=self._known_fields, axis=0
        )

        new_grav_obs = type(self).from_dataframe(combined_df, use_index=True)
        new_grav_obs.set_fixed_time_datum(
            self.params.fixed_time_datum, set_tdelta=False
        )
        new_grav_obs.set_timedelta_unit(self.params.timedelta_unit, set_tdelta=False)
        new_grav_obs.set_tdelta()

        if regen_obs_ids:
            new_grav_obs.set_obs_id()

        return new_grav_obs


class GravitySurvey:
    """Class to store gravity observations and sites and facilitate running gSolve.

    Parameters
    ----------
    obs : GravityObservations
        The gravity observations object.
    sites : GravitySites
        The gravity sites object.

    """

    observations: GravityObservations
    sites: GravitySites

    def __init__(self, obs: GravityObservations, sites: GravitySites) -> None:
        self.observations = obs
        self.sites = sites
        self.observations.check_data()
        self.sites.check_data()

    def __copy__(self) -> Self:
        return type(self)(obs=self.observations.copy(), sites=self.sites.copy())

    def copy(self) -> Self:
        """Return a deep copy."""
        return copy.copy(self)

    @classmethod
    def from_excel(
        cls,
        fname: FilePath,
        ignore_unknown_fields: bool = True,
        parse_split_datetime: bool = True,
    ) -> Self:
        """Read gravity observations and sites from an excel file.

        Parameters
        ----------
        fname : str or PathLike
            The path to the excel file.
        ignore_unknown_fields : bool, default is True
            Ignore unknown fields in the excel file.
        parse_split_datetime : bool, default is True
            Parse split datetime fields into a single datetime column.

        Returns
        -------
        GravitySurvey
            The gravity survey object.
        """
        obs = GravityObservations.from_excel(
            fname,
            ignore_unknown_fields=ignore_unknown_fields,
            parse_split_datetime=parse_split_datetime,
        )
        sites = GravitySites.from_excel(
            fname,
            ignore_unknown_fields=ignore_unknown_fields,
        )
        return cls(obs, sites)

    def apply_dial_to_mgal(
        self,
        converter: MeterReadingConverter,
        input_column_name: str = "meter_reading",
        output_column_name: str = "meter_reading_mgal",
    ) -> None:
        """Apply dial to mgal conversion to observations.

        Parameters
        ----------
        converter : MeterReadingConverter, optional
            The dial to mgal converter object. If None, meter_reading
            data are assumed to be in mgal and no conversion is applied.
        input_column_name : str, default='meter_reading'
            The input column name to convert.
        output_column_name : str, default='meter_reading_mgal'
            The output column name to store the converted data.
        """
        self.observations.apply_dial_to_mgal(
            converter=converter,
            input_column_name=input_column_name,
            output_column_name=output_column_name,
        )

    def apply_earth_tide_correction(
        self, tide_corrector: EarthTideCorrectionProvider, **kwargs
    ) -> None:
        """Apply earth tide correction to observations."""
        self.observations.apply_earth_tide_correction(
            self.sites, tide_corrector, **kwargs
        )

    def set_calibration_factor(
        self, calibration_factor: float = 1.0, meter_id: str | None = None
    ) -> None:
        """Set gravity meter calibration factor on observations."""
        self.observations.set_calibration_factor(calibration_factor, meter_id=meter_id)

    def calculate_tide_corrected_gravity(self) -> None:
        """Calculate tide-corrected gravity for observations."""
        self.observations.calculate_tide_corrected_gravity()

    def set_reference_gravity(
        self,
        ref_grav: ReferenceGravity | pd.DataFrame,
        reset: bool = False,
    ) -> None:
        """Set reference gravity values for sites."""
        self.sites.set_reference_gravity(ref_grav, reset)

    def pre_flight_check(self, warn: bool = True) -> bool:
        """Check data are valid before performing network adjustment.

        Parameters
        ----------
        warn : bool, default=True
            If True, print a warning for each issue. If False, only return True/False.

        Returns
        -------
        bool
            True if data are valid, False otherwise.
        """
        rval = True
        if not self.observations.check_data(warn=warn):
            rval = False
        if not self.sites.check_data(warn=warn):
            rval = False

        warner = GSolveDataWarning(prefix="Pre-flight checks", show=warn)

        # check that all sites in observations have a corresponding site in sites
        m = self.observations.data["site_id"].isin(self.sites.data.index)
        if not m.all():
            missing = self.observations.data.loc[~m, "site_id"].unique().tolist()
            warner(f"Observations without corresponding site data: {missing}")
            rval = False
        warner.final_msg()

        return rval

    def solve_lstsq(
        self,
        method: SolverMethod | int,
        percentile_clipping: float = 100,
        use_loops: bool = True,
        *,
        verbose: bool = True,
    ) -> GSolveResults:
        """Perform network adjustment on gravity observations.

        Parameters
        ----------
        method : SolverMethod | int
            The solver method to use for the least squares adjustment. Accepts a
            ``SolverMethod`` member or the equivalent ``int``:

                - ``SolverMethod.NORMAL`` (``1``)
                - ``SolverMethod.DECOUPLED`` (``2``)
                - ``SolverMethod.CONSTRAINED`` (``3``)
        percentile_clipping : float, default=100
            The percentile of residuals to use for clipping.  Values outside this
            percentile will be excluded from the adjustment.  Must be between 0 and 100.
        use_loops : bool, default=True
            If True, compute drift on a loop-by-loop basis. If False, compute a single
            drift adjustment for all data.
        verbose : bool, default=True
            If True, print the drift rate and drift-fit R² for each loop when the
            solve finishes.

        Returns
        -------
        GSolveResults
            The results of the network adjustment.
        """
        self.observations.set_tdelta()

        td_column = "loop_tdelta" if use_loops else "survey_tdelta"

        isactive = self.observations.data["active"]
        cols = ["site_id", td_column, "loop", "gravity_corr", "meter_reading_mgal"]
        obs = (
            self.observations.data.loc[isactive, cols]
            .copy()
            .rename(columns={td_column: "timedelta", "gravity_corr": "gravity"})
        )
        ties = self.sites.get_ties()
        results = call_gsolve_lstsq(
            obs=obs,
            ref_sites=ties,
            method=method,
            percentile_clipping=percentile_clipping,
            use_loops=use_loops,
            verbose=verbose,
        )
        return results

    def solve_calibration_factor(
        self,
        method: SolverMethod | int = SolverMethod.DECOUPLED,
        percentile_clipping: float = 100,
        use_loops: bool = True,
        *,
        verbose: bool = True,
    ) -> GSolveResults:
        """Solve for gravity meter calibration factor.

        Parameters
        ----------
        method : SolverMethod | {1, 2, 3}
            The solver method to use for the least squares adjustment.
            Method 2 - 'Decoupled least squares' is the appropriate strategy
            for determining calibrations.
        percentile_clipping : float, default=100
            The percentile of residuals to use for clipping.  Values outside this
            percentile will be excluded from the adjustment.  Must be between 0 and 100.
        use_loops : bool, default=True
            If True, compute drift on a loop-by-loop basis. If False, compute a single
            drift adjustment for all data.
        verbose : bool, default=True
            If True, print the drift rate and drift-fit R² for each loop when the
            solve finishes.

        Returns
        -------
        GSolveResults
            The results of the network adjustment with calibration_factor attribute set.
        """
        meter_ids = self.observations.data["meter_id"].unique()
        if len(meter_ids) > 1:
            msg = (
                "Calibration factor can only be calculated for a single instrument. "
                f"Observations include data from {len(meter_ids)} meter_id's = {meter_ids}"
            )
            raise ValueError(msg)

        self.observations.set_tdelta()

        td_column = "loop_tdelta" if use_loops else "survey_tdelta"

        isactive = self.observations.data["active"]
        cols = ["site_id", td_column, "loop", "gravity_corr", "meter_reading_mgal"]
        obs = (
            self.observations.data.loc[isactive, cols]
            .copy()
            .rename(columns={td_column: "timedelta", "gravity_corr": "gravity"})
        )
        ties = self.sites.get_ties()
        results = call_gsolve_calibration(
            obs=obs,
            ref_sites=ties,
            method=method,
            percentile_clipping=percentile_clipping,
            use_loops=use_loops,
            verbose=verbose,
        )
        return results

    def merge(
        self,
        other: Self,
        *,
        if_duplicate_loops: Literal["error", "keep", "drop", "rename"] = "error",
        if_duplicate_obs_ids: Literal[
            "error", "drop", "rename", "regenerate"
        ] = "error",
        if_duplicate_sites: Literal["drop", "error"] = "drop",
    ) -> Self:
        """Merge GravitySurvey objects.

        Returns a new instance containing copies of the input data. Non-data attributes
        of the new object (e.g. timedelta_unit) are set from the calling object.

        Parameters
        ----------
        other : GravitySurvey
            The ``GravitySurvey`` object to be merged.
        if_duplicate_loops : {'error', 'keep', 'drop', 'rename'}, default is 'error'
            How to handle situations where duplicate 'loop' identifiers are exist in
            ``other.obs``:

                - 'error' : raise a ValueError
                - 'keep' : duplicates are unchanged
                - 'drop' : drop duplicate data from ``other`` prior to merging
                - 'rename' : rename the duplicate loops by adding suffix '_merged'.

        if_duplicate_obs_ids : {'error', 'drop', 'rename', 'regenerate'}, default is 'error'
            How to handle situations where duplicate 'obs_id' values exist in ``other.obs``

                - 'error' : raise a ValueError.
                - 'drop' : drop duplicate data from ``other`` prior to merging.
                - 'rename' : rename the duplicate obs_id's by adding suffix '_merged'
                - 'regenerate' : generate new obs_id's for all data in the
                  merged object.

        if_duplicate_sites : {'drop', 'error'}, default is "drop"
            How to handle duplicate site_id's in ``other.sites``.

                - "drop": drop the duplicates.
                - "error": raise a ValueError.

        Returns
        -------
        GravitySurvey
            The new GravitySurvey object.

        See Also
        --------
        GravityObservations.merge :
        GravitySites.merge :
        """
        if not isinstance(other, type(self)):
            msg = (
                f"invalid type for other: "
                f"expected {type(self).__name__}, got {type(other)}"
            )
            raise TypeError(msg)

        merged_obs = self.observations.merge(
            other.observations,
            if_duplicate_loops=if_duplicate_loops,
            if_duplicate_obs_ids=if_duplicate_obs_ids,
        )
        merged_sites = self.sites.merge(other.sites, if_duplicate=if_duplicate_sites)

        return type(self)(obs=merged_obs, sites=merged_sites)
