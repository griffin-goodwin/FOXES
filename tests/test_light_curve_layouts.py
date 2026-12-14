"""Light-curve layouts: the grid of region panels, the highlighted overlay, and how many regions show."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgb, to_rgba
import numpy as np
import pytest

import helio_foxes as foxes
from helio_foxes._plotting.light_curves import _spread
from helio_foxes._plotting.style import CONTEXT_COLOR, HARP_COLORS, Style, ink_on, on_image


def many_regions(count, *, snapshot=False, noaa=None):
    """Regions 1000, 1001, ... side by side, each ten times weaker than the one before.

    ``noaa(k)`` gives region k's NOAA_ARS; by default the even ones have one number and the odd ones none.
    """
    noaa = noaa or (lambda k: f"{13000 + k}" if k % 2 == 0 else None)
    regions = [{"HARPNUM": 1000 + k, "NOAA_ARS": noaa(k),
                "top_pct": 0, "left_pct": 100 * k / count, "width_pct": 100 / count, "height_pct": 100}
               for k in range(count)]
    predictions = []
    for minute in range(3):
        values = np.array([[10.0 ** -(4 + k) * (1 + minute % 2) for k in range(count)]])
        predictions.append(foxes.Prediction(
            metadata=foxes.api.ObservationMetadata(f"2023-08-01 00:0{minute}", (7, 1, count)),
            total_flux=values.sum(), flux_map=values, flux_std_map=values * 0.2, ground_truth=values.sum() * 1.5,
            harp_contributions=regions,
        ))
    image = foxes.Observation.snapshot(np.ones((1, count)), timestamp="2023-08-01 00:01", wavelength=193)
    return foxes.PredictionTimeSeries(tuple(predictions), snapshot=image if snapshot else None)


def panels_of(ax):
    """The grid's region panels, in reading order (they share their x-axis with the first)."""
    siblings = set(ax.get_shared_x_axes().get_siblings(ax))
    return [panel for panel in ax.figure.axes if panel in siblings]


def curve(panel):
    return next(line for line in panel.lines if line.get_label().startswith("HARP "))


def test_grid_is_the_default_with_one_panel_per_region_by_peak():
    ax = many_regions(3).plot_light_curves()
    panels = panels_of(ax)
    assert panels[0] is ax and len(panels) == 3
    for rank, panel in enumerate(panels):
        assert [line.get_label() for line in panel.lines] == [
            "FOXES Full Disk", "GOES XRS-B", f"HARP {1000 + rank}"]
        assert to_rgb(curve(panel).get_color()) == to_rgb(HARP_COLORS[rank])
        tag, name = panel.texts
        assert tag.get_text() == str(rank + 1)
        assert to_rgb(tag.get_bbox_patch().get_facecolor()) == to_rgb(HARP_COLORS[rank])
        assert name.get_text() == ("1000 (AR13000)", "1001", "1002 (AR13002)")[rank]
        assert len(panel.collections) == 2  # The full disk's and the region's 68% bands.
    assert panels[0].get_title(loc="left") == "Peak X2.0 at 00:01"
    assert len({panel.get_ylim() for panel in panels}) == 1  # Heights compare across panels.
    figure = ax.figure
    # The event (integrated prediction, then GOES), then how many regions.
    assert figure.get_suptitle() == ("Integrated FOXES Prediction Peak: X2.2 at 00:01  ·  GOES XRS-B Peak: X3.3 at 00:01"
                                     "\nHARPs by Peak Flux")
    assert [text.get_text() for text in figure.legends[0].texts] == ["FOXES Full Disk", "GOES XRS-B", "68% Interval"]
    assert not any(panel.tables for panel in figure.axes)
    plt.close(figure)


def test_max_regions_caps_the_panels_and_says_how_many_are_hidden():
    series = many_regions(10)
    ax = series.plot_light_curves()
    assert [curve(panel).get_label() for panel in panels_of(ax)] == [f"HARP {1000 + k}" for k in range(8)]
    assert ax.figure.get_suptitle().endswith("\nTop 8 of 10 HARPs by Peak Flux")
    plt.close(ax.figure)

    ax = series.plot_light_curves(max_regions=None, columns=5)
    panels = panels_of(ax)
    assert len(panels) == 10
    assert [panel.get_subplotspec().rowspan.start for panel in panels] == [0] * 5 + [1] * 5
    # Eight colors, then grey.
    assert [to_rgb(curve(panel).get_color()) for panel in panels[7:]] == [
        to_rgb(HARP_COLORS[7]), to_rgb(CONTEXT_COLOR), to_rgb(CONTEXT_COLOR)]
    assert ax.figure.get_suptitle().endswith("\nHARPs by Peak Flux")
    plt.close(ax.figure)

    ax = series.plot_light_curves(max_regions=2, min_peak_flux=1e-10)
    assert ax.figure.get_suptitle().endswith("\nTop 2 of 10 HARPs by Peak Flux")
    plt.close(ax.figure)


def test_long_noaa_lists_are_cut_short_and_never_squeeze_the_panels():
    def drawn(noaa):
        ax = many_regions(4, snapshot=True, noaa=noaa).plot_light_curves(show_snapshot=True)  # Two by two.
        ax.figure.canvas.draw()  # Constrained layout runs when the figure is drawn.
        panels = panels_of(ax)
        names = [panel.texts[1].get_text() for panel in panels]
        widths = [round(panel.get_position().width, 4) for panel in panels]
        labels = [panel.get_xlabel() for panel in panels]
        offsets = [panel.xaxis.get_major_formatter().get_offset() for panel in panels]
        plt.close(ax.figure)
        return names, widths, labels, offsets

    short_names, short_widths, _, _ = drawn(lambda k: f"{13000 + k}")
    # Region k has k + 2 NOAA numbers: three still fit, more show two and a count.
    names, widths, labels, offsets = drawn(lambda k: ",".join(str(13000 + 10 * k + n) for n in range(k + 2)))
    assert names == ["1000 (AR13000/13001)", "1001 (AR13010/13011/13012)", "1002 (AR13020/13021 +2)",
                     "1003 (AR13030/13031 +3)"]
    assert short_names[0] == "1000 (AR13000)"
    assert widths == short_widths  # The names don't take room from the panels.
    # The date is in the label under the bottom panels, not squeezed in at the end of every axis.
    assert labels == ["", "", "Time (UTC), 2023-08-01", "Time (UTC), 2023-08-01"]
    assert offsets == [""] * 4


def test_harp_names_can_cut_a_long_noaa_list_short():
    from helio_foxes._plotting.common import harp_name

    assert harp_name(14830, "14481,14483,14485") == "14830 (AR14481/14483/14485)"
    assert harp_name(14830, "14481,14483,14485", max_ars=3) == "14830 (AR14481/14483/14485)"
    assert harp_name(14830, "14481,14483,14485,14486,14490", max_ars=3) == "14830 (AR14481/14483 +3)"
    assert harp_name(14830, None, max_ars=3) == "14830"


def test_hiding_regions_keeps_numbers_and_colors():
    series = many_regions(5)
    ax = series.plot_light_curves(harpnums=[1001, 1003, 1004], max_regions=2)
    panels = panels_of(ax)
    assert [curve(panel).get_label() for panel in panels] == ["HARP 1001", "HARP 1003"]
    assert [panel.texts[0].get_text() for panel in panels] == ["1", "2"]  # Ranked among the requested regions.
    plt.close(ax.figure)
    ax = series.plot_light_curves(harpnums=[1001, 1003, 1004], min_peak_flux=1e-6)
    assert [panel.texts[0].get_text() for panel in panels_of(ax)] == ["1"]
    assert to_rgb(curve(ax).get_color()) == to_rgb(HARP_COLORS[0])
    plt.close(ax.figure)


def test_grid_snapshot_boxes_the_plotted_regions_and_marks_every_panel():
    ax = many_regions(4, snapshot=True).plot_light_curves(show_snapshot=True, max_regions=3)
    panels = panels_of(ax)
    assert len(panels) == 3
    assert all(any(line.get_label() == "AIA Snapshot" for line in panel.lines) for panel in panels)
    # One panel to the right: the flux map (on the colorbar's log scale) over the grey AIA image.
    snapshot_ax = next(panel for panel in ax.figure.axes if panel.get_title().startswith("FOXES Flux over AIA 193 Å"))
    assert snapshot_ax.get_position().x0 > max(panel.get_position().x1 for panel in panels)
    aia_image, flux_image = snapshot_ax.images
    assert aia_image.get_cmap().name == "gray" and isinstance(flux_image.norm, LogNorm)
    assert [to_rgba(patch.get_edgecolor()) for patch in snapshot_ax.patches] == [
        to_rgba(on_image(color)) for color in HARP_COLORS[:3]]
    assert [text.get_text() for text in snapshot_ax.texts] == ["1", "2", "3"]
    assert "AIA Snapshot" in [text.get_text() for text in ax.figure.legends[0].texts]
    plt.close(ax.figure)


def test_overlay_draws_on_your_axes_and_the_grid_into_your_figure_or_on_one_axes_without_regions():
    series = many_regions(3)
    fig, own = plt.subplots()
    assert series.plot_light_curves(layout="overlay", ax=own) is own
    assert sum(line.get_label().startswith("HARP ") for line in own.lines) == 3
    plt.close(fig)

    ax = series.plot_light_curves(harpnums=[])
    assert [line.get_label() for line in ax.lines] == ["FOXES Full Disk", "GOES XRS-B"]
    assert ax.figure.axes == [ax]
    plt.close(ax.figure)


def test_overlay_colors_the_strongest_and_greys_the_rest():
    ax = many_regions(7).plot_light_curves(layout="overlay", highlight=2)
    colors = {line.get_label(): to_rgb(line.get_color()) for line in ax.lines if line.get_label().startswith("HARP ")}
    assert colors == {f"HARP {1000 + k}": to_rgb(HARP_COLORS[k] if k < 2 else CONTEXT_COLOR) for k in range(7)}
    assert len(ax.collections) == 3  # Only the two highlighted regions get bands, plus the full disk.
    widths = {line.get_label(): line.get_linewidth() for line in ax.lines}
    assert widths["HARP 1006"] < widths["HARP 1000"]
    assert "Weaker Regions" in [text.get_text() for text in ax.get_legend().texts]
    table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables).get_celld()
    assert [to_rgb(table[(row, 0)].get_facecolor()) for row in (1, 2, 3)] == [
        to_rgb(HARP_COLORS[0]), to_rgb(HARP_COLORS[1]), to_rgb(CONTEXT_COLOR)]
    plt.close(ax.figure)

    ax = many_regions(3).plot_light_curves(layout="overlay", highlight=0)
    assert len(ax.collections) == 1  # No region is highlighted, so only the full disk has a band.
    plt.close(ax.figure)


@pytest.mark.parametrize("layout, options, match", [
    ("grid", {"max_regions": 0}, "max_regions"),
    ("overlay", {"max_regions": 2.5}, "max_regions"),
    ("grid", {"max_regions": True}, "max_regions"),
    ("overlay", {"highlight": -1}, "highlight"),
    ("overlay", {"highlight": 1.5}, "highlight"),
    ("grid", {"columns": 0}, "columns"),
    ("grid", {"legend": "none"}, "legend"),
    ("overlay", {"legend": "none"}, "legend"),
    # An option for the other layout is an error, not ignored.
    ("grid", {"highlight": 2}, "Only layout='overlay' takes highlight"),
    ("grid", {"show_table": False, "legend": "compact"}, "Only layout='overlay' takes show_table, legend='compact'"),
    ("overlay", {"columns": 2}, "Only layout='grid' takes columns"),
    ("stacked", {}, "layout must be 'grid' or 'overlay'"),
])
def test_invalid_layout_options(layout, options, match):
    with pytest.raises(ValueError, match=match):
        many_regions(2).plot_light_curves(layout=layout, **options)


def test_the_grid_is_the_default_and_takes_no_axes_of_yours():
    series = many_regions(3)
    ax = series.plot_light_curves(legend=False)
    assert len(panels_of(ax)) == 3 and not ax.figure.legends
    plt.close(ax.figure)

    fig, own = plt.subplots()
    with pytest.raises(ValueError, match="Only layout='overlay' takes ax"):
        series.plot_light_curves(ax=own)
    assert series.plot_light_curves(layout="overlay", ax=own) is own
    plt.close(fig)

    ax = series.plot_light_curves(layout="overlay", highlight=1)
    assert len(ax.collections) == 2  # The one highlighted region's band and the full disk's.
    plt.close(ax.figure)


def test_spread_keeps_order_centres_groups_and_stays_inside():
    assert _spread([0.1, 0.5, 0.9], gap=0.05) == pytest.approx([0.1, 0.5, 0.9])
    assert _spread([0.5, 0.5, 0.5], gap=0.1) == pytest.approx([0.4, 0.5, 0.6])
    assert _spread([0.3, 0.3, 0.42], gap=0.1) == pytest.approx([0.24, 0.34, 0.44])  # Groups merge.
    assert _spread([0.99, 1.0], gap=0.1) == pytest.approx([0.9, 1.0])
    assert _spread([0.0, 0.0], gap=0.1) == pytest.approx([0.0, 0.1])


def test_color_helpers():
    assert [Style.of().region(rank) for rank in (0, 7, 8, 20)] == [
        to_rgb(HARP_COLORS[0]), to_rgb(HARP_COLORS[7]), to_rgb(CONTEXT_COLOR), to_rgb(CONTEXT_COLOR)]
    assert ink_on("#eda100") == "black" and ink_on("#2a78d6") == "white"
    assert on_image("black") == pytest.approx((0.3, 0.3, 0.3)) and on_image("white") == (1, 1, 1)


def test_dark_theme_uses_dark_steps_and_leaves_matplotlib_as_it_was():
    from helio_foxes._plotting.style import HARP_COLORS_DARK

    series = many_regions(3, snapshot=True)
    ax = series.plot_light_curves(show_snapshot=True, theme="dark")
    figure = ax.figure
    assert to_rgb(figure.get_facecolor()) == (0, 0, 0) and to_rgb(ax.get_facecolor()) == (0, 0, 0)
    assert [to_rgb(curve(panel).get_color()) for panel in panels_of(ax)] == [
        to_rgb(color) for color in HARP_COLORS_DARK[:3]]
    assert to_rgb(ax.yaxis.get_ticklabels()[0].get_color()) == (1, 1, 1)  # Made while the theme was on.
    assert to_rgb(figure._suptitle.get_color()) == (1, 1, 1)
    assert plt.rcParams["axes.facecolor"] == "white"  # Only that plot was dark.
    plt.close(figure)

    ax = series.plot_light_curves(layout="overlay", theme="dark")
    full_disk = next(line for line in ax.lines if line.get_label() == "FOXES Full Disk")
    assert to_rgb(full_disk.get_color()) == (1, 1, 1)
    table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables).get_celld()
    assert to_rgb(table[(1, 1)].get_facecolor()) == (0, 0, 0)
    assert to_rgb(table[(1, 1)].get_text().get_color()) == (1, 1, 1)
    plt.close(ax.figure)

    ax = series.predictions[0].plot_flux_map(min_harp_flux=0, theme="dark")
    assert to_rgb(ax.title.get_color()) == (1, 1, 1)
    plt.close(ax.figure)


def test_theme_none_follows_the_current_style_and_light_overrides_it():
    series = many_regions(2)
    with plt.style.context("dark_background"):
        ax = series.plot_light_curves()
        assert to_rgb(ax.get_facecolor()) == (0, 0, 0)
        plt.close(ax.figure)
        ax = series.plot_light_curves(theme="light")
        assert to_rgb(ax.get_facecolor()) == (1, 1, 1)
        assert to_rgb(curve(ax).get_color()) == to_rgb(HARP_COLORS[0])
        plt.close(ax.figure)
    with pytest.raises(ValueError, match="theme"):
        series.plot_light_curves(theme="sepia")


def test_dark_bands_are_equally_light_and_light_bands_are_a_tint():
    from helio_foxes._plotting.style import HARP_COLORS_DARK, band_alpha, luminance, mix

    for color in HARP_COLORS_DARK:
        alpha = band_alpha(color, (0, 0, 0))
        assert 0.25 <= alpha <= 0.6
        assert luminance(mix((0, 0, 0), color, alpha)) == pytest.approx(0.04, abs=0.002)
    assert band_alpha("#2a78d6", (1, 1, 1)) == 0.18


def test_interval_sets_the_band_level_and_its_legend_key():
    series = many_regions(2)
    curves = series.harp_light_curves()
    ax = series.plot_light_curves(layout="overlay", interval=95)
    for band, harpnum in zip(ax.collections, (1000, 1001)):
        ys = np.concatenate([path.vertices[:, 1] for path in band.get_paths()])
        assert min(ys) == pytest.approx(curves[harpnum]["lower_95"].min())
        assert max(ys) == pytest.approx(curves[harpnum]["upper_95"].max())
    assert "95% Interval" in [text.get_text() for text in ax.get_legend().texts]
    plt.close(ax.figure)

    ax = series.plot_light_curves(interval=90)
    curve_1000 = curves[1000]
    log_sigma = np.log(curve_1000["upper_68"] / curve_1000["total_flux"])  # The 68% band is ±1σ in log space.
    ys = np.concatenate([path.vertices[:, 1] for path in ax.collections[-1].get_paths()])  # After the full disk's.
    assert max(ys) == pytest.approx((curve_1000["total_flux"] * np.exp(1.644854 * log_sigma)).max(), rel=1e-5)
    assert "90% Interval" in [text.get_text() for text in ax.figure.legends[0].texts]
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="interval"):
        series.plot_light_curves(interval=100)


def gappy_series(minutes, missing, *, snapshot_minute=None):
    """HARP 1000 in every prediction; HARP 2000 everywhere except at ``missing`` minutes."""
    box_a = {"HARPNUM": 1000, "top_pct": 0, "left_pct": 0, "width_pct": 50, "height_pct": 100}
    box_b = {"HARPNUM": 2000, "top_pct": 0, "left_pct": 50, "width_pct": 50, "height_pct": 100}
    predictions = []
    for minute in minutes:
        values = np.array([[2e-6, 3e-7 * (1 + minute / 100)]])
        predictions.append(foxes.Prediction(
            metadata=foxes.api.ObservationMetadata(f"2024-03-23 01:{minute:02d}", (7, 1, 2)),
            total_flux=values.sum(), flux_map=values, flux_std_map=values * 0.2,
            harp_contributions=[box_a] + ([] if minute in missing else [box_b]),
        ))
    image = None
    if snapshot_minute is not None:
        image = foxes.Observation.snapshot(np.ones((1, 2)), timestamp=f"2024-03-23 01:{snapshot_minute:02d}",
                                           wavelength=193)
    return foxes.PredictionTimeSeries(tuple(predictions), snapshot=image)


def test_short_harp_gaps_take_the_nearest_box_and_long_or_open_ones_stay_empty():
    minutes = list(range(0, 50, 2))
    series = gappy_series(minutes, missing={20, 22, 24})
    curve = series.harp_light_curves()[2000]
    gap = curve.index[[minutes.index(m) for m in (20, 22, 24)]]
    # The flux in the gap is still each prediction's own map, summed in the borrowed box.
    np.testing.assert_allclose(curve.loc[gap, "total_flux"], [3e-7 * (1 + m / 100) for m in (20, 22, 24)])
    assert curve.loc[gap, "filled_box"].all() and not curve.drop(gap)["filled_box"].any()
    assert curve.loc[gap, "upper_68"].notna().all()
    assert series.harp_light_curves(fill_gaps=False)[2000].loc[gap, "total_flux"].isna().all()

    # Never before a region first appears (or after it last does).
    late = gappy_series(list(range(10)), missing={0, 1}).harp_light_curves()[2000]
    assert late["total_flux"].iloc[:2].isna().all() and not late["filled_box"].any()
    # Seen 59 minutes apart on either side: bridged (an hour is the limit, see below).
    assert gappy_series([0, 5, 59], missing={5}).harp_light_curves()[2000]["total_flux"].notna().all()


def test_hour_long_gaps_are_not_bridged():
    from datetime import timedelta

    from helio_foxes.api import _nearest_box

    hour = timedelta(hours=1)
    times = [foxes.parse_timestamp("2024-03-23 01:00") + timedelta(minutes=m) for m in (0, 30, 61)]
    assert _nearest_box({0: "a", 2: "c"}, 1, times, hour) is None  # 61 minutes between sightings.
    times[2] = times[0] + timedelta(minutes=60)
    assert _nearest_box({0: "a", 2: "c"}, 1, times, hour) == "a"  # Ties go to the earlier box.


def test_max_gap_sets_the_longest_bridged_gap():
    from datetime import timedelta

    # Seen at 00 and 59: a 59-minute gap between sightings.
    series = gappy_series([0, 5, 59], missing={5}, snapshot_minute=5)
    bridged = lambda **options: series.harp_light_curves(**options)[2000]["filled_box"].any()  # noqa: E731
    assert bridged() and bridged(max_gap="59min") and bridged(max_gap=timedelta(hours=2))
    assert not bridged(max_gap="30min") and not bridged(max_gap=timedelta(minutes=58))
    assert not bridged(fill_gaps=False, max_gap="2h")

    # The plot passes it on to the curves and the snapshot's boxes.
    ax = series.plot_light_curves(show_snapshot=True, max_gap="30min")
    snapshot_ax = next(panel for panel in ax.figure.axes if panel.get_title().startswith("FOXES Flux over AIA"))
    assert [text.get_text() for text in snapshot_ax.texts] == ["1"]
    plt.close(ax.figure)

    for bad in ("soon", 30, True, "0min", "-1h", timedelta(0)):
        with pytest.raises(ValueError, match="max_gap"):
            series.harp_light_curves(max_gap=bad)
        with pytest.raises(ValueError, match="max_gap"):
            series.plot_light_curves(max_gap=bad)


def test_snapshot_boxes_a_filled_region_dashed_over_the_aia_image():
    series = gappy_series(list(range(0, 30, 2)), missing={12, 14}, snapshot_minute=14)
    ax = series.plot_light_curves(show_snapshot=True)
    snapshot_ax = next(panel for panel in ax.figure.axes if panel.get_title().startswith("FOXES Flux over AIA"))
    styles = {text.get_text(): patch.get_linestyle() for text, patch in zip(snapshot_ax.texts, snapshot_ax.patches)}
    assert styles["1"] == "-" and styles["2"] != "-"  # Region 2000 borrows its box: dashed.
    np.testing.assert_array_equal(snapshot_ax.images[0].get_array(), series.snapshot.aia_data[0])
    plt.close(ax.figure)
    ax = series.plot_light_curves(show_snapshot=True, fill_gaps=False)
    snapshot_ax = next(panel for panel in ax.figure.axes if panel.get_title().startswith("FOXES Flux over AIA"))
    assert [text.get_text() for text in snapshot_ax.texts] == ["1"]
    plt.close(ax.figure)
