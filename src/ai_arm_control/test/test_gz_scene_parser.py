import pytest

from ai_arm_control.gz_scene_parser import (
    parse_collision_box_size,
    parse_model_dimensions,
    parse_model_pose,
)


SAMPLE_SCENE = """
header {
}
name: "empty"
model {
  name: "true_red_box"
  id: 42
  pose {
    position {
      x: 0.2
      y: 0.3
      z: 0.05
    }
    orientation {
      x: 0.0
      y: 0.0
      z: 0.0
      w: 1.0
    }
  }
  link {
    name: "link"
    pose {
      position {
        x: 0.0
        y: 0.0
        z: 0.0
      }
    }
    collision {
      name: "collision"
      geometry {
        box {
          size {
            x: 0.08
            y: 0.06
            z: 0.04
          }
        }
      }
    }
    visual {
      name: "visual"
      geometry {
        box {
          size {
            x: 0.05
            y: 0.05
            z: 0.05
          }
        }
      }
    }
  }
  bounding_box {
    min_corner {
      x: 0.16
      y: 0.27
      z: 0.03
    }
    max_corner {
      x: 0.24
      y: 0.33
      z: 0.07
    }
  }
}
model {
  name: "my_robot"
  id: 1
}
"""


class TestGzSceneParser:
    def test_parse_collision_box_prefers_collision_over_visual(self):
        dims = parse_model_dimensions(SAMPLE_SCENE, 'true_red_box', 'link')
        assert dims == pytest.approx((0.08, 0.06, 0.04), abs=1e-6)

    def test_parse_model_pose(self):
        pose = parse_model_pose(SAMPLE_SCENE, 'true_red_box')
        assert pose == pytest.approx((0.2, 0.3, 0.05), abs=1e-6)

    def test_unknown_model_returns_none(self):
        assert parse_model_dimensions(SAMPLE_SCENE, 'missing_model') is None

    def test_bounding_box_fallback_without_link(self):
        scene = """
        model {
          name: "box_only_aabb"
          bounding_box {
            min_corner { x: 1.0 y: 2.0 z: 0.5 }
            max_corner { x: 1.1 y: 2.2 z: 0.8 }
          }
        }
        """
        dims = parse_model_dimensions(scene, 'box_only_aabb', link_name='')
        assert dims == pytest.approx((0.1, 0.2, 0.3), abs=1e-6)
