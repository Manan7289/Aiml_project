"""Post-processing of building masks into map-ready outlines (v2).

clean_mask     fill small holes inside roofs (skylights, shadows) and drop specks
regularise     turn each building's pixel outline into a polygon a surveyor would draw:
               wobble removed (Douglas-Peucker), and a near-rectangular building snapped to
               its minimum rotated rectangle, so walls come out straight and at right angles
rasterise      polygons back to a label map, so the effect on IoU can be measured

Both steps are scored on the test tiles in ml/study.py: they are only worth keeping if
the outlines get tidier without losing accuracy. (backend/regularise.py in the SIH app
straightens shared PARCEL boundaries; this is the per-building equivalent.)
"""
import numpy as np

SIMPLIFY_M = 0.6      # outline wobble below ~2 px at 0.3 m/px is noise
RECT_FILL = 0.85      # a building filling >= 85% of its rotated bounding rectangle becomes that rectangle


def clean_mask(mask, gsd=0.3, min_hole_m2=10.0, min_obj_m2=15.0):
    from skimage.morphology import remove_small_holes, remove_small_objects
    m = mask.astype(bool)
    m = remove_small_holes(m, max(1, int(min_hole_m2 / gsd ** 2)))
    return remove_small_objects(m, max(1, int(min_obj_m2 / gsd ** 2)))


def polygons(lab):
    """Label map -> {label: shapely Polygon} in pixel coordinates (x right, y down)."""
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union
    out = {}
    for geom, v in shapes(lab.astype(np.int32), mask=lab > 0, connectivity=8):
        g = shape(geom)
        out[int(v)] = unary_union([out[int(v)], g]) if int(v) in out else g
    return out


def regularise_polygon(poly, gsd=0.3):
    tol = SIMPLIFY_M / gsd
    p = poly.buffer(0).simplify(tol, preserve_topology=True)
    if p.is_empty:
        return poly
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda g: g.area)
    rect = p.minimum_rotated_rectangle
    if rect.area > 0 and p.area / rect.area >= RECT_FILL:
        return rect
    return p


def regularise(lab, gsd=0.3):
    """-> {label: regularised Polygon} in pixel coordinates."""
    return {k: regularise_polygon(p, gsd) for k, p in polygons(lab).items()}


def rasterise(polys, shape):
    from rasterio.features import rasterize
    if not polys:
        return np.zeros(shape, np.int32)
    # larger first, so where two regularised outlines overlap the smaller building stays visible
    items = sorted(polys.items(), key=lambda kv: -kv[1].area)
    return rasterize([(p, k) for k, p in items], out_shape=shape, dtype="int32")
