from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes._secondary_axes import SecondaryAxis
from matplotlib.ticker import FuncFormatter


def set_datetime_secondary_axis(
    ax: plt.Axes,
    t0: datetime,
    t_delta_unit: str = "1h",
    label: str | None = "UTC Datetime",
    location: str = "top",
) -> SecondaryAxis:
    """Add secondary UTC datetime axis to plot where primary axis is a t_delta.

    Parameters
    ----------
    ax : Axes
        The axes where secondary axis will be added.
    t0: datetime
        The datum for calculating t_delta
    t_delta_unit: str, default '1h'
        The time delta unit, default '1h' is 1 hour.
    label: str
        The secondary axis label.
    location: str, default is 'top'
        The secondary axis location.

    Returns
    -------
    SecondaryAxis
    """
    unit_converter = 86400.0 / pd.Timedelta(t_delta_unit).total_seconds()

    def hours_to_dates(h):
        return mdates.date2num(t0) + h / unit_converter

    def dates_to_hours(d):
        return (d - mdates.date2num(t0)) * unit_converter

    def first_tick_date_formatter(x, pos) -> str:
        dt: datetime = mdates.num2date(x)
        # Show full date on the first tick, or if it's midnight (00:00:00)
        if pos == 0:
            return dt.strftime("%Y-%m-%d\n%H:%M")
        return dt.strftime("%H:%M")

    locator = mdates.AutoDateLocator()
    formatter = FuncFormatter(first_tick_date_formatter)

    sec_ax = ax.secondary_xaxis(
        location=location, functions=(hours_to_dates, dates_to_hours)
    )
    if label is not None:
        sec_ax.set_xlabel(label)
    sec_ax.xaxis.set_major_locator(locator)
    sec_ax.xaxis.set_major_formatter(formatter)

    return sec_ax
