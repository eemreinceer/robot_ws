"""
Parse gz.msgs.Scene protobuf text from `gz service .../scene/info`.

Used by vision_node to read spawned model pose and collision box dimensions.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

Vector3 = Tuple[float, float, float]


def extract_braced_block(text: str, start_index: int) -> Optional[str]:
    """Return substring for balanced `{...}` starting at start_index (at `{`)."""
    if start_index < 0 or start_index >= len(text) or text[start_index] != '{':
        return None
    depth = 0
    for i in range(start_index, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[start_index : i + 1]
    return None


def find_named_entity_block(
    text: str, entity_keyword: str, entity_name: str
) -> Optional[str]:
    """Find a `model {` / `link {` block whose `name:` matches entity_name."""
    pattern = re.compile(rf'\b{entity_keyword}\s*\{{', re.MULTILINE)
    name_re = re.compile(rf'name:\s*"{re.escape(entity_name)}"')
    for match in pattern.finditer(text):
        brace_start = match.end() - 1
        block = extract_braced_block(text, brace_start)
        if block and name_re.search(block):
            return block
    return None


def _parse_vector3_fields(block: str, field_name: str) -> Optional[Vector3]:
    """Parse `field_name { x: ... y: ... z: ... }` inside block."""
    pattern = re.compile(
        rf'{field_name}\s*\{{[^}}]*?'
        r'x:\s*([-+eE0-9.]+)\s+'
        r'y:\s*([-+eE0-9.]+)\s+'
        r'z:\s*([-+eE0-9.]+)',
        re.DOTALL,
    )
    match = pattern.search(block)
    if not match:
        return None
    return float(match.group(1)), float(match.group(2)), float(match.group(3))


def parse_pose_position(model_block: str) -> Optional[Vector3]:
    """Model pose position (link/model origin in world)."""
    pose_match = re.search(r'\bpose\s*\{', model_block)
    if not pose_match:
        return None
    pose_block = extract_braced_block(model_block, pose_match.end() - 1)
    if not pose_block:
        return None
    return _parse_vector3_fields(pose_block, 'position')


def parse_boxgeom_size(geometry_block: str) -> Optional[Vector3]:
    """Parse `box { size { x y z } }` inside a geometry block."""
    box_match = re.search(r'\bbox\s*\{', geometry_block)
    if not box_match:
        return None
    box_block = extract_braced_block(geometry_block, box_match.end() - 1)
    if not box_block:
        return None
    return _parse_vector3_fields(box_block, 'size')


def parse_collision_box_size(link_block: str) -> Optional[Vector3]:
    """First box collision geometry size on a link."""
    for collision_match in re.finditer(r'\bcollision\s*\{', link_block):
        collision_block = extract_braced_block(link_block, collision_match.end() - 1)
        if not collision_block:
            continue
        geom_match = re.search(r'\bgeometry\s*\{', collision_block)
        if not geom_match:
            continue
        geom_block = extract_braced_block(collision_block, geom_match.end() - 1)
        if not geom_block:
            continue
        size = parse_boxgeom_size(geom_block)
        if size is not None:
            return size
    return None


def parse_visual_box_size(link_block: str) -> Optional[Vector3]:
    """First box visual geometry size on a link."""
    for visual_match in re.finditer(r'\bvisual\s*\{', link_block):
        visual_block = extract_braced_block(link_block, visual_match.end() - 1)
        if not visual_block:
            continue
        geom_match = re.search(r'\bgeometry\s*\{', visual_block)
        if not geom_match:
            continue
        geom_block = extract_braced_block(visual_block, geom_match.end() - 1)
        if not geom_block:
            continue
        size = parse_boxgeom_size(geom_block)
        if size is not None:
            return size
    return None


def parse_bounding_box_size(model_block: str) -> Optional[Vector3]:
    """Axis-aligned bounding box extents from min/max corners."""
    bb_match = re.search(r'\bbounding_box\s*\{', model_block)
    if not bb_match:
        return None
    bb_block = extract_braced_block(model_block, bb_match.end() - 1)
    if not bb_block:
        return None
    for min_key, max_key in (
        ('min_corner', 'max_corner'),
        ('min', 'max'),
    ):
        lo = _parse_vector3_fields(bb_block, min_key)
        hi = _parse_vector3_fields(bb_block, max_key)
        if lo is not None and hi is not None:
            return (
                abs(hi[0] - lo[0]),
                abs(hi[1] - lo[1]),
                abs(hi[2] - lo[2]),
            )
    return None


def parse_model_dimensions(
    scene_text: str,
    model_name: str,
    link_name: str = 'link',
) -> Optional[Vector3]:
    """
    Return (width, depth, height) for a model in a Scene protobuf text dump.

    Priority: link collision box > link visual box > model AABB > any model box.
    """
    model_block = find_named_entity_block(scene_text, 'model', model_name)
    if not model_block:
        return None

    if link_name:
        link_block = find_named_entity_block(model_block, 'link', link_name)
        if link_block:
            size = parse_collision_box_size(link_block)
            if size is not None:
                return size
            size = parse_visual_box_size(link_block)
            if size is not None:
                return size

    size = parse_bounding_box_size(model_block)
    if size is not None:
        return size

    # Last resort: any box geom anywhere in the model subtree.
    for geom_match in re.finditer(r'\bgeometry\s*\{', model_block):
        geom_block = extract_braced_block(model_block, geom_match.end() - 1)
        if geom_block:
            size = parse_boxgeom_size(geom_block)
            if size is not None:
                return size
    return None


def parse_model_pose(
    scene_text: str, model_name: str
) -> Optional[Vector3]:
    """World position of model origin from Scene message."""
    model_block = find_named_entity_block(scene_text, 'model', model_name)
    if not model_block:
        return None
    return parse_pose_position(model_block)
