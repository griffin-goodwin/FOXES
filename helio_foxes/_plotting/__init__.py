"""How FOXES draws its plots.

The plots are methods on the result classes in :mod:`helio_foxes.api`, and
their docstrings say what each plot shows and what every option does. Each
method hands the drawing to one function here:

- :meth:`Prediction.plot_flux_map <helio_foxes.Prediction.plot_flux_map>` and
  :meth:`~helio_foxes.Prediction.plot_uncertainty_map`: ``flux_map.py``.
- :meth:`PredictionTimeSeries.plot_light_curves
  <helio_foxes.PredictionTimeSeries.plot_light_curves>`: ``light_curves.py``.

Both use:

- ``style.py``: light and dark themes, and every color the plots use.
- ``common.py``: a new figure, the region table, and a region's name.

Each module starts with its main function, followed by its helpers in the
order that function uses them. Nothing here is public API.

These modules import matplotlib, so :mod:`helio_foxes.api` imports them only
inside the plot methods: ``import helio_foxes`` never loads matplotlib.
"""
