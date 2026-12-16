# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene's compositor, as AutoSolve uses it: the footage, with each pinned plane's
image laid on it, under the render.

Create 3D Scene (Blender's Setup Tracking Scene) builds a tree with the footage
undistorted under the render layers. A pinned plane goes in right after the footage's
Movie Clip node, before the undistortion, because plane tracks are in the footage's
own pixels:

    Movie Clip ─► Alpha Over (plane 1) ─► Alpha Over (plane 2) ─► Movie Distortion ─► ...
    Image ─► Plane Track Deform ─┘

Without a 3D scene there is no tree yet; pinning makes one: Movie Clip, the planes,
Scale to the render size, output. Rendering it needs no camera (no Render Layers node).
Blender's setup makes a new tree each time, so Create 3D Scene pins the planes again.
"""
import bpy

KEY = "autosolve_plane"  # on our nodes: the plane's name
TREE = "AutoSolve Compositing"


def _footage(tree, clip):
    return next((n for n in tree.nodes if n.bl_idname == "CompositorNodeMovieClip" and n.clip == clip), None)


def _new_tree(scene, clip):
    tree = bpy.data.node_groups.new(TREE, "CompositorNodeTree")
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    mc = tree.nodes.new("CompositorNodeMovieClip")
    mc.clip, mc.location = clip, (-400, 0)
    sc = tree.nodes.new("CompositorNodeScale")
    sc.inputs["Type"].default_value = "Render Size"
    out = tree.nodes.new("NodeGroupOutput")
    out.location = (400, 0)
    tree.links.new(mc.outputs["Image"], sc.inputs["Image"])
    tree.links.new(sc.outputs["Image"], out.inputs[0])
    if scene.compositing_node_group is not None:
        scene.compositing_node_group.use_fake_user = True  # kept, as Blender's setup does
    scene.compositing_node_group = tree
    return tree


def _nodes(tree, name):
    return [n for n in tree.nodes if n.get(KEY) == name]


def pinned(scene):
    """Names of the planes pinned in the scene's compositor."""
    tree = scene.compositing_node_group
    return sorted({n[KEY] for n in tree.nodes if KEY in n}) if tree else []


def pinned_image(scene, name):
    """The image the plane `name` shows in the render (None if it isn't pinned)."""
    tree = scene.compositing_node_group
    node = next((n for n in _nodes(tree, name) if n.bl_idname == "CompositorNodeImage"), None) if tree else None
    return node.image if node else None


def pin(scene, clip, plane):
    """Lay plane.image on the footage along the plane track, in the render. Pinning a
    pinned plane again refreshes it (a new image, say). Raises ValueError when the
    compositor has no footage of this clip to lay it on."""
    from .plane_blender import OBJECT
    tree = scene.compositing_node_group
    if tree is None:
        tree = _new_tree(scene, clip)
    unpin(scene, plane.name)
    mc = _footage(tree, clip)
    if mc is None:
        raise ValueError(f"the compositor has no Movie Clip node showing {clip.name}")
    src = mc.outputs["Image"]
    targets = [l.to_socket for l in src.links]
    x, y = mc.location
    k = len(pinned(scene))
    img = tree.nodes.new("CompositorNodeImage")
    img.image, img.location = plane.image, (x, y - 300 - 250 * k)
    if plane.image is not None and plane.image.source in {"MOVIE", "SEQUENCE"}:
        img.frame_duration = plane.image.frame_duration
        img.frame_start = clip.frame_start
        img.use_auto_refresh = True
    deform = tree.nodes.new("CompositorNodePlaneTrackDeform")
    deform.clip, deform.tracking_object, deform.plane_track_name = clip, OBJECT, plane.name
    deform.location = (x + 200, y - 300 - 250 * k)
    over = tree.nodes.new("CompositorNodeAlphaOver")
    over.location = (x + 400, y - 150 - 250 * k)
    for n, label in ((img, "Image"), (deform, "Deform"), (over, "Over")):
        n[KEY], n.label = plane.name, f"{plane.name}: {label}"
    tree.links.new(img.outputs["Image"], deform.inputs["Image"])
    tree.links.new(src, over.inputs["Background"])
    tree.links.new(deform.outputs["Image"], over.inputs["Foreground"])
    for t in targets:
        tree.links.new(over.outputs["Image"], t)
    _match_footage(scene, clip)


def unpin(scene, name):
    """Take the plane `name` out of the render; the footage chain closes behind it."""
    tree = scene.compositing_node_group
    if tree is None:
        return False
    nodes = _nodes(tree, name)
    over = next((n for n in nodes if n.bl_idname == "CompositorNodeAlphaOver"), None)
    if over is not None:
        bg = over.inputs["Background"].links
        targets = [l.to_socket for l in over.outputs["Image"].links]
        if bg:
            for t in targets:
                tree.links.new(bg[0].from_socket, t)
    for n in nodes:
        tree.nodes.remove(n)
    return bool(nodes)


def _match_footage(scene, clip):
    """Frames, size and colour as the clip, so a frame renders as the shot."""
    from .ui_preview import _sync_scene_to_clip
    _sync_scene_to_clip(scene, clip)
    scene.render.use_compositing = True
    if scene.view_settings.view_transform != "Standard":
        # AgX would tone-map the footage (see scene.py).
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
