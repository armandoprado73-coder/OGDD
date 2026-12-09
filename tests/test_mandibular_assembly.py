import numpy as np
import pytest

from ogdd.anatomy.balkwill import BalkwillTriangle
from ogdd.anatomy.bonwill import BonwillTriangle
from ogdd.anatomy.hinge_axis import HingeAxis
from ogdd.anatomy.landmark import Landmark
from ogdd.anatomy.mandibular_assembly import (
    MandibularAssembly,
    MandibularPosition,
)
from ogdd.mesh import Mesh
from ogdd.articulator.bonwill_builder import BonwillBuilder
from ogdd.articulator.configuration import ArticulatorConfiguration


@pytest.fixture
def mandibular_assembly() -> MandibularAssembly:
    left_condyle = Landmark(
        name="LEFT_CONDYLE",
        point=np.array([-55.0, 0.0, 0.0]),
        reference_used="condylar center",
    )

    right_condyle = Landmark(
        name="RIGHT_CONDYLE",
        point=np.array([55.0, 0.0, 0.0]),
        reference_used="condylar center",
    )

    left_posterior = Landmark(
        name="LEFT_SECOND_MOLAR",
        point=np.array([-50.0, 20.0, 0.0]),
        reference_used="distobuccal cusp",
    )

    right_posterior = Landmark(
        name="RIGHT_SECOND_MOLAR",
        point=np.array([50.0, 20.0, 0.0]),
        reference_used="distobuccal cusp",
    )

    dental_midline = Landmark(
        name="DENTAL_MIDLINE",
        point=np.array([0.0, 100.0, 0.0]),
        reference_used="mandibular dental midline",
    )

    mesh = Mesh(
        vertices=np.array([
            [-50.0, 20.0, 0.0],
            [50.0, 20.0, 0.0],
            [0.0, 100.0, 0.0],
            [0.0, 60.0, -20.0],
        ]),
        faces=np.array([
            [0, 1, 2],
            [0, 2, 3],
        ]),
    )

    balkwill = BalkwillTriangle(
        left_posterior=left_posterior,
        right_posterior=right_posterior,
        dental_midline=dental_midline,
    )

    bonwill = BonwillTriangle(
        left_condyle=left_condyle,
        right_condyle=right_condyle,
        dental_midline=dental_midline,
    )

    hinge_axis = HingeAxis(
        left_condyle=left_condyle,
        right_condyle=right_condyle,
    )

    return MandibularAssembly(
        mesh=mesh,
        balkwill=balkwill,
        bonwill=bonwill,
        hinge_axis=hinge_axis,
    )


def test_mandibular_assembly_creation(
    mandibular_assembly: MandibularAssembly,
) -> None:
    assert mandibular_assembly.mesh.vertex_count == 4

    assert (
        mandibular_assembly.hinge_axis.length
        == pytest.approx(110.0)
    )


def test_position_at_returns_mandibular_position(
    mandibular_assembly: MandibularAssembly,
) -> None:
    position = mandibular_assembly.position_at(
        angle_degrees=30.0,
    )

    assert isinstance(
        position,
        MandibularPosition,
    )

    assert position.angle_degrees == pytest.approx(
        30.0
    )


def test_position_at_moves_all_structures_together(
    mandibular_assembly: MandibularAssembly,
) -> None:
    position = mandibular_assembly.position_at(
        angle_degrees=30.0,
    )

    mesh_midline = position.mesh.vertices[2]

    balkwill_midline = (
        position.balkwill.dental_midline.point
    )

    bonwill_midline = (
        position.bonwill.dental_midline.point
    )

    assert np.allclose(
        mesh_midline,
        balkwill_midline,
    )

    assert np.allclose(
        balkwill_midline,
        bonwill_midline,
    )


def test_position_at_keeps_hinge_axis_fixed(
    mandibular_assembly: MandibularAssembly,
) -> None:
    position = mandibular_assembly.position_at(
        angle_degrees=30.0,
    )

    assert (
        position.hinge_axis
        is mandibular_assembly.hinge_axis
    )

    assert np.allclose(
        position.bonwill.left_condyle.point,
        mandibular_assembly.hinge_axis.left_condyle.point,
    )

    assert np.allclose(
        position.bonwill.right_condyle.point,
        mandibular_assembly.hinge_axis.right_condyle.point,
    )


def test_position_at_zero_returns_closed_geometry(
    mandibular_assembly: MandibularAssembly,
) -> None:
    position = mandibular_assembly.position_at(
        angle_degrees=0.0,
    )

    assert np.allclose(
        position.mesh.vertices,
        mandibular_assembly.mesh.vertices,
    )

    assert np.allclose(
        position.balkwill.dental_midline.point,
        mandibular_assembly.balkwill.dental_midline.point,
    )

    assert np.allclose(
        position.bonwill.dental_midline.point,
        mandibular_assembly.bonwill.dental_midline.point,
    )


def test_positions_do_not_accumulate_rotation(
    mandibular_assembly: MandibularAssembly,
) -> None:
    position_10 = mandibular_assembly.position_at(
        angle_degrees=10.0,
    )

    position_30 = mandibular_assembly.position_at(
        angle_degrees=30.0,
    )

    direct_position_30 = (
        mandibular_assembly.position_at(
            angle_degrees=30.0,
        )
    )

    assert not np.allclose(
        position_10.mesh.vertices,
        position_30.mesh.vertices,
    )

    assert np.allclose(
        position_30.mesh.vertices,
        direct_position_30.mesh.vertices,
    )


def test_negative_opening_angle_is_rejected(
    mandibular_assembly: MandibularAssembly,
) -> None:
    with pytest.raises(
        ValueError,
        match="cannot be negative",
    ):
        mandibular_assembly.position_at(
            angle_degrees=-1.0,
        )


@pytest.mark.parametrize("balkwill_angle", [22.0, 25.0, 30.0])
@pytest.mark.parametrize("opening", [0.0, 0.1, 5.0, 30.0])
def test_opening_preserves_balkwill_bonwill_angle_and_mesh_attachment(
    mandibular_assembly, balkwill_angle, opening,
):
    balkwill = mandibular_assembly.balkwill
    bonwill = BonwillBuilder.build(
        coordinate_system=balkwill.coordinate_system,
        dental_midline=balkwill.dental_midline,
        configuration=ArticulatorConfiguration(
            balkwill_angle_degrees=balkwill_angle,
        ),
    )
    assembly = MandibularAssembly(
        mesh=mandibular_assembly.mesh,
        balkwill=balkwill,
        bonwill=bonwill,
        hinge_axis=HingeAxis(
            left_condyle=bonwill.left_condyle,
            right_condyle=bonwill.right_condyle,
        ),
    )
    original = assembly.mesh.vertices.copy()
    initial_angle = balkwill.plane.angle_to(bonwill.plane)
    assert initial_angle == pytest.approx(balkwill_angle)

    position = assembly.position_at(opening)
    assert position.balkwill.plane.angle_to(position.bonwill.plane) == (
        pytest.approx(initial_angle)
    )
    np.testing.assert_allclose(
        position.mesh.vertices[:3],
        [position.balkwill.left_posterior.point,
         position.balkwill.right_posterior.point,
         position.balkwill.dental_midline.point],
        atol=1e-10,
    )
    for condyle in ("right_condyle", "left_condyle"):
        initial_distances = np.linalg.norm(
            original - getattr(bonwill, condyle).point, axis=1,
        )
        moved_distances = np.linalg.norm(
            position.mesh.vertices - getattr(position.bonwill, condyle).point,
            axis=1,
        )
        np.testing.assert_allclose(moved_distances, initial_distances, atol=1e-10)
    np.testing.assert_array_equal(assembly.mesh.vertices, original)
