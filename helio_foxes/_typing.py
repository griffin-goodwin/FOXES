"""Names used in FOXES's type hints, kept here so the code modules stay readable.

These are for type checkers and editors: Pylance uses them to check calls
and to show what a function accepts when you hover over it. Nothing in
FOXES imports this module when it runs. The other modules import it inside
``if TYPE_CHECKING:``, which is False at runtime, and with
``from __future__ import annotations`` Python keeps every hint as plain text
and never evaluates it. So this file adds no import time, and a mistake in
it can only make the editor's checks wrong, never the results.

Most hints use standard types directly. The two names defined here stand in
for types that are long to write out and used in many places.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

if TYPE_CHECKING:
    # Only the type checker reads these, so importing this module never loads matplotlib.
    from matplotlib.axes import Axes as Axes
    from matplotlib.colors import Colormap as Colormap
    from matplotlib.figure import Figure as Figure
    from matplotlib.patches import Patch as Patch
    from matplotlib.patches import Rectangle as Rectangle
    from matplotlib.table import Table as Table
    from matplotlib.typing import ColorType as ColorType
    from numpy.typing import ArrayLike as ArrayLike
    from sunpy.timeseries import GenericTimeSeries as GenericTimeSeries

#: Any time :func:`helio_foxes.parse_timestamp` accepts.
TimeLike: TypeAlias = datetime | date | np.datetime64 | str
#: ``on_progress(done, total, message)``, called by the MCP server at each slow step.
ProgressCallback: TypeAlias = Callable[[int, int, str], None]
