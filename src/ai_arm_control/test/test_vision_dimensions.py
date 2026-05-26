import pytest
from ai_arm_control.gz_scene_parser import parse_model_dimensions


class TestVisionDimensionsParsing:
    def test_scene_collision_dimensions_not_hardcoded(self):
        """Gazebo scene collision box overrides fixed 0.05 fallback."""
        scene = """
        model {
          name: "true_red_box"
          link {
            name: "link"
            collision {
              geometry {
                box { size { x: 0.07 y: 0.07 z: 0.07 } } }
              }
            }
          }
        }
        """
        dims = parse_model_dimensions(scene, 'true_red_box', 'link')
        assert dims == pytest.approx((0.07, 0.07, 0.07), abs=1e-6)


class TestObjectCenterCalculation:
    def test_box_center_z(self):
        """Nesne zemin uzerinde: merkez z = ground_z + height/2"""
        ground_z = 0.025
        height = 0.05
        center_z = ground_z + height / 2.0
        assert center_z == pytest.approx(0.05, abs=1e-6)

    def test_tall_box_center_z(self):
        """Yuksek nesne"""
        ground_z = 0.025
        height = 0.15
        center_z = ground_z + height / 2.0
        assert center_z == pytest.approx(0.10, abs=1e-6)
