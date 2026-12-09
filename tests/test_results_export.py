"""Tests for point-7 clinical result exports."""

from __future__ import annotations

import csv
from dataclasses import replace
import os

import numpy as np
import pytest
from scipy.ndimage import label

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtCore import QSize
from PySide6.QtGui import QColor, QImage
from PySide6.QtPdf import QPdfDocument
from PySide6.QtWidgets import QApplication

from ogdd.app.results_export import ResultsExporter, StudyResultsSnapshot


@pytest.fixture(scope="module")
def qt_application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def snapshot() -> StudyResultsSnapshot:
    return StudyResultsSnapshot(
        study_name="Paciente de prueba",
        source_files={
            "maxillary_rc": "maxilar.stl",
            "mandibular_rc": "mandibula.stl",
            "mic_record": "registro.stl",
        },
        mounting={
            "intercondylar_width": 110.0,
            "balkwill_angle_degrees": 25.0,
            "right_condylar_guidance_degrees": 45.0,
            "left_condylar_guidance_degrees": 46.0,
            "functional_path_mm": 17.0,
        },
        functional_limits=(
            {
                "kind": "protrusive_edge_to_edge",
                "base_opening_angle_degrees": 0.2,
                "adjustment_angle_degrees": -0.1,
                "total_opening_angle_degrees": 0.1,
                "lateral_angle_degrees": 0.0,
                "protrusion_distance_mm": 7.3,
            },
        ),
        rc_mic={
            "converged": True,
            "maxillary_rmse_mm": 0.00000076,
            "mandibular_rmse_mm": 0.00202872,
            "right_vector_mm": [0.1, -0.2, 0.3],
            "right_distance_mm": 0.37416574,
            "left_vector_mm": [-0.4, 0.5, -0.6],
            "left_distance_mm": 0.87749644,
        },
        generated_at_utc="2026-09-14T04:00:00+00:00",
    )


def test_csv_rows_identify_mcd_axes(snapshot) -> None:
    rows = ResultsExporter.csv_rows(snapshot)

    assert ("axes", "convention", "AD2_MCD", "") in rows
    assert ("axes", "positive_x", "anterior", "") in rows
    assert ("axes", "transverse_representation", "magnitude_and_patient_direction", "") in rows
    assert ("axes", "transverse_aggregation", "bilateral_signed_mean", "") in rows
    assert ("axes", "positive_z", "inferior", "") in rows


def test_csv_export_converts_components_and_preserves_rmse(tmp_path, snapshot) -> None:
    path = tmp_path / "results.csv"

    ResultsExporter.export_csv(path, snapshot)

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    right_x = next(row for row in rows if row["metric"] == "right_x")
    mandibular_rmse = next(
        row for row in rows if row["metric"] == "mandibular_rmse"
    )
    assert right_x == {
        "section": "rc_mic",
        "metric": "right_x",
        "value": "-0.2",
        "unit": "mm",
    }
    assert mandibular_rmse["value"] == "0.00202872"


def test_pdf_html_escapes_study_name_and_lists_diagnosis(snapshot) -> None:
    altered = StudyResultsSnapshot(
        **{
            **snapshot.__dict__,
            "study_name": "Paciente <A&B>",
        }
    )

    html = ResultsExporter.pdf_html(altered)

    assert "Paciente &lt;A&amp;B&gt;" in html
    assert "Diagnóstico RC - MIC" in html
    assert "X -0.2000 mm, Z -0.3000 mm" in html
    assert "X +0.5000 mm, Z +0.6000 mm" in html
    assert "Y 0.1500 mm | izquierda" in html
    assert "+X anterior, +Z inferior" in html
    assert "RMSE mandibular" in html


def test_exports_convert_each_time_without_mutating_stored_vectors(snapshot):
    original = {side: list(snapshot.rc_mic[f"{side}_vector_mm"])
                for side in ("right", "left")}
    first = ResultsExporter.csv_rows(snapshot)
    ResultsExporter.pdf_html(snapshot)
    assert ResultsExporter.csv_rows(snapshot) == first
    for side, vector in original.items():
        assert snapshot.rc_mic[f"{side}_vector_mm"] == vector


def test_csv_and_pdf_share_mcd_components_and_keep_magnitudes(snapshot):
    rows = {(section, metric): value for section, metric, value, _
            in ResultsExporter.csv_rows(snapshot)}
    for side, expected in (("right", [-0.2, -0.3]),
                           ("left", [0.5, 0.6])):
        assert [rows[("rc_mic", f"{side}_{axis}")]
                for axis in "xz"] == expected
        assert ("rc_mic", f"{side}_y") not in rows
        assert rows[("rc_mic", f"{side}_distance")] == (
            snapshot.rc_mic[f"{side}_distance_mm"]
        )
    assert rows[("rc_mic", "transverse_y_magnitude")] == pytest.approx(0.15)
    assert rows[("rc_mic", "transverse_y_direction")] == "left"


@pytest.mark.parametrize("right_x, left_x, magnitude, direction, text", [
    (2, 4, 3, "right", "derecha"),
    (2, -4, 1, "left", "izquierda"),
    (2, -2, 0, "none", "sin desplazamiento"),
])
def test_pdf_and_csv_share_one_bilateral_transverse_result(
    snapshot, right_x, left_x, magnitude, direction, text,
):
    diagnosis = dict(snapshot.rc_mic)
    diagnosis.update(right_vector_mm=[right_x, 0, 0],
                     left_vector_mm=[left_x, 0, 0])
    snapshot = replace(snapshot, rc_mic=diagnosis)
    rows = {(section, metric): value for section, metric, value, _
            in ResultsExporter.csv_rows(snapshot)}
    assert rows[("rc_mic", "transverse_y_magnitude")] == magnitude
    assert rows[("rc_mic", "transverse_y_direction")] == direction
    html = ResultsExporter.pdf_html(snapshot)
    assert f"Y {magnitude:.4f} mm | {text}" in html
    assert html.count("Y transversal (promedio bilateral)") == 1
    assert ("rc_mic", "right_y") not in rows
    assert ("rc_mic", "left_y") not in rows


def test_pdf_export_creates_valid_pdf_header(
    tmp_path,
    snapshot,
    qt_application,
) -> None:
    path = tmp_path / "results.pdf"

    ResultsExporter.export_pdf(path, snapshot)

    assert path.read_bytes().startswith(b"%PDF-")
    assert path.stat().st_size > 5_000


def test_visual_page_has_eight_clinical_positions(snapshot) -> None:
    image_urls = {
        "overlay_right": "ogdd-image:///overlay_right",
        "overlay_front": "ogdd-image:///overlay_front",
        "overlay_left": "ogdd-image:///overlay_left",
        "right_canine": None,
        "protrusive": "ogdd-image:///protrusive",
        "left_canine": None,
        "centric_top": "ogdd-image:///centric_top",
        "centric_bottom": "ogdd-image:///centric_bottom",
    }

    html = ResultsExporter.pdf_html(snapshot, image_urls=image_urls)

    assert "Registro visual del montaje" in html
    assert "Vista derecha" in html
    assert "Vista frontal" in html
    assert "Vista izquierda" in html
    assert "Canina derecha" in html
    assert "Borde a borde" in html
    assert "Canina izquierda" in html
    assert "RC - vista superior" in html
    assert "RC - vista inferior" in html
    assert 'src="ogdd-image:///centric_bottom"' in html
    assert html.count('class="report-header"') == 2
    assert html.count('ogdd-logo.png') == 2
    assert 'src="ogdd-image:///centric_top"' in html
    assert html.count("Posición no registrada") >= 2


@pytest.mark.parametrize("capture_mode", ["mixed", "all", "none"])
@pytest.mark.parametrize("all_limits", [False, True])
def test_pdf_with_visual_captures_has_two_pages(
    tmp_path,
    snapshot,
    qt_application,
    capture_mode,
    all_limits,
) -> None:
    capture = tmp_path / "capture.png"
    image = QImage(960, 720, QImage.Format.Format_RGB32)
    image.fill(QColor("#263944"))
    assert image.save(str(capture))
    captures = {
        "overlay_right": capture,
        "overlay_front": capture,
        "overlay_left": capture,
        "right_canine": None,
        "protrusive": capture,
        "left_canine": None,
        "centric_top": capture,
        "centric_bottom": capture,
    }
    if capture_mode != "mixed":
        captures = {
            key: capture if capture_mode == "all" else None
            for key in captures
        }
    if all_limits:
        snapshot = replace(snapshot, functional_limits=tuple(
            {**snapshot.functional_limits[0], "kind": kind}
            for kind in (
                "protrusive_edge_to_edge",
                "right_canine_cusp_to_cusp",
                "left_canine_cusp_to_cusp",
            )
        ))
    path = tmp_path / "visual-results.pdf"

    ResultsExporter.export_pdf(
        path,
        snapshot,
        visual_captures=captures,
    )

    document = QPdfDocument()
    assert document.load(str(path)) == QPdfDocument.Error.None_
    assert document.pageCount() == 2
    # Text extraction varies across native PDF font engines. Validate the
    # actual rendered pages on both platforms; HTML tests
    # above separately check the clinical labels and numerical values.
    results = document.render(0, QSize(595, 842)).convertToFormat(
        QImage.Format.Format_RGBA8888
    )
    assert not results.isNull()
    pixels = np.frombuffer(results.constBits(), dtype=np.uint8).reshape(
        results.height(), results.bytesPerLine()
    )[:, : results.width() * 4].reshape(results.height(), results.width(), 4)
    ink_y, ink_x = np.where(
        (pixels[:, :, 3] > 0) & np.any(pixels[:, :, :3] < 240, axis=2)
    )
    assert len(ink_x) > 1000
    # The declared 14 mm PDF margin must not acquire Qt's extra 2 cm margin.
    assert 35 < ink_x.min() < 45
    assert 35 < ink_y.min() < 50
    visual = document.render(1, QSize(595, 842)).convertToFormat(
        QImage.Format.Format_RGBA8888
    )
    assert not visual.isNull()
    pixels = np.frombuffer(visual.constBits(), dtype=np.uint8).reshape(
        visual.height(), visual.bytesPerLine()
    )[:, : visual.width() * 4].reshape(visual.height(), visual.width(), 4)
    # Font metrics can shift cards slightly, so locate each image by its test
    # color instead of requiring identical pixel coordinates on every OS.
    capture_pixels = (pixels[:, :, 3] > 0) & np.all(
        np.abs(pixels[:, :, :3].astype(int) - (38, 57, 68)) <= 3, axis=2
    )
    components, count = label(capture_pixels)
    areas = np.bincount(components.ravel())[1:]
    expected_count = sum(capture is not None for capture in captures.values())
    assert count == expected_count, areas.tolist()
    assert np.all(areas > 5000), areas.tolist()
    document.close()
