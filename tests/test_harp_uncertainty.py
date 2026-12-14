"""Regional variance aggregation and its region table."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import helio_foxes


def box(harpnum=1234, *, top=0, left=0, width=100, height=100):
    return {"HARPNUM": harpnum, "top_pct": top, "left_pct": left,
            "width_pct": width, "height_pct": height}


def prediction(regions, *, with_uncertainty=True, metadata=None):
    return helio_foxes.Prediction(
        metadata=metadata, total_flux=1e-7,
        flux_map=np.array([[1, 2], [3, 4]]) * 1e-8,
        flux_std_map=(np.array([[3, 4], [0, 12]]) * 1e-9 if with_uncertainty else None),
        harp_contributions=regions,
    )


def test_harp_quadrature_matches_flux_geometry_and_does_not_mutate_regions():
    regions = [box(), box(2, top=50, height=50), box(3, height=50), box(4, width=10, height=10)]
    result = prediction(regions)
    assert [row["total_flux"] for row in result.harp_contributions] == pytest.approx([1e-7, 3e-8, 7e-8, 0])
    # sqrt(3**2 + 4**2 + 12**2) = 13, not the sum of sigmas (19).
    assert [row["flux_std"] for row in result.harp_contributions] == pytest.approx(
        [13e-9, 5e-9, 12e-9, 0], abs=1e-20,
    )
    assert all("flux_std" not in row for row in regions)


def test_variances_are_squared_in_float64_to_preserve_small_values():
    result = helio_foxes.Prediction(
        total_flux=1e-20, flux_map=np.ones((1, 2)) * 5e-21,
        flux_std_map=np.array([[3, 4]], dtype=np.float32) * 1e-30,
        harp_contributions=[box()],
    )
    assert result.harp_contributions[0]["flux_std"] == pytest.approx(5e-30, rel=1e-6, abs=0)


def test_deterministic_prediction_has_no_uncertainty_instead_of_reusing_stale_value():
    region = {**box(), "flux_std": 9e-9}
    result = prediction([region], with_uncertainty=False)
    assert result.harp_contributions[0]["flux_std"] is None
    assert region["flux_std"] == 9e-9


@pytest.mark.parametrize("uncertainty,match", [
    (np.ones((3, 3)), "match flux_map shape"),
    (np.array([[0, 0], [0, np.nan]]), "finite and nonnegative"),
    (np.array([[0, 0], [0, -1]]), "finite and nonnegative"),
])
def test_prediction_rejects_invalid_uncertainty_maps(uncertainty, match):
    with pytest.raises(ValueError, match=match):
        helio_foxes.Prediction(total_flux=4e-9, flux_map=np.ones((2, 2)) * 1e-9,
                         flux_std_map=uncertainty, harp_contributions=[box()])


@pytest.mark.parametrize("show_uncertainty", [False, True])
@pytest.mark.parametrize("with_uncertainty", [False, True])
def test_uncertainty_column_toggle_does_not_change_results(show_uncertainty, with_uncertainty):
    result = prediction([box()], with_uncertainty=with_uncertainty)
    ax = result.plot_flux_map(show_harp_boxes=True, min_harp_flux=0, show_harp_uncertainty=show_uncertainty)
    header, row = table_rows(ax)
    assert ax.texts[0].get_text() == "1"
    assert row[:3] == ["1", "1234", "1.00e-07"]
    assert ("± std" in header) is (show_uncertainty and with_uncertainty)
    if "± std" in header:
        assert row[header.index("± std")] == "1.3e-08"
    assert result.harp_contributions[0]["flux_std"] == (pytest.approx(13e-9) if with_uncertainty else None)
    plt.close(ax.figure)


def test_explicit_boxes_get_uncertainty_from_prediction_map(monkeypatch):
    metadata = helio_foxes.api.ObservationMetadata(timestamp="2023-08-01", image_shape=(7, 2, 2))
    result = prediction(None, metadata=metadata)
    monkeypatch.setattr(helio_foxes.HARPProcessor, "fetch", lambda *a, **kw: pytest.fail("Plot must not query"))
    ax = result.plot_flux_map(min_harp_flux=0, harp_regions=[box(top=50, height=50)])
    header, row = table_rows(ax)
    assert row[header.index("Flux (W/m²)")] == "3.00e-08"
    assert row[header.index("± std")] == "5.0e-09"
    assert result.harp_contributions is None
    plt.close(ax.figure)


def test_numbers_sit_in_the_top_left_corner_of_their_boxes_by_flux_rank():
    regions = [box(1, top=50, height=50), box(2, height=50), box(3, width=50, height=50)]  # 3e-8, 7e-8, 3e-8
    ax = prediction(regions).plot_flux_map(min_harp_flux=0, harp_label_fontsize=10)
    for number, patch in zip(ax.texts, ax.patches):
        corner = patch.get_bbox()
        assert number.xy == (corner.x0, corner.y1)
        assert number.get_ha() == "left" and number.get_va() == "top"
        assert number.xyann == (1.5, -1.5)  # Just inside the box.
        assert number.get_fontsize() == 10
    assert [number.get_text() for number in ax.texts] == ["1", "2", "3"]
    assert [row[1] for row in table_rows(ax)[1:]] == ["2", "1", "3"]  # Most flux first; ties by HARP number.
    plt.close(ax.figure)


def test_hidden_regions_are_counted_in_the_table_title():
    ax = prediction([box(1, top=50, height=50), box(2, height=50)]).plot_flux_map(min_harp_flux=5e-8)
    table_ax = next(panel for panel in ax.figure.axes if panel.tables)
    assert table_ax.get_title(loc="left") == "HARPs by Predicted Flux (Top 1 of 2)"
    assert [row[1] for row in table_rows(ax)[1:]] == ["2"]
    plt.close(ax.figure)


def table_rows(ax):
    """The region table's text, header row first, without the colour-swatch column."""
    table = next(panel.tables[0] for panel in ax.figure.axes if panel.tables)
    cells = table.get_celld()
    rows, columns = (1 + max(key[i] for key in cells) for i in (0, 1))
    return [[cells[(row, column)].get_text().get_text() for column in range(1, columns)] for row in range(rows)]
