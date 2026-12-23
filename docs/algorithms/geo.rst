Geographic features
===================

Geographic features are derived inside the core by a *feature pipeline*
(``bamboo_forest_core::features``, ADR-19) from raw coordinate columns and reference
layers of geometries. The pipeline is fitted with the model and stored in its
binary file, so Python and JavaScript compute the same values. Usage is described
in :ref:`geographic-features`.

Geometry input
--------------

The core reads well-known text (WKT, and PostGIS EWKT with an ``SRID=n;``
prefix), well-known binary (ISO WKB and PostGIS EWKB, either byte order, also as
hexadecimal text) and GeoJSON (geometries, ``Feature``, ``GeometryCollection``,
``FeatureCollection`` for layers). Z and M ordinates are dropped. Every geometry is
flattened into its points, line strings and polygons (rings, exterior first).

Regions: three-stage containment
--------------------------------

A ``region`` layer answers "which polygons contain the point":

1. **Bounding boxes.** The boxes of all polygons (each part of a multipolygon
   separately) are indexed by a static bounding-volume hierarchy, built by median
   splits on the longest axis of the box centres. A query visits only the boxes
   that contain the point.
2. **Convex hull.** Each polygon keeps the convex hull of its exterior ring
   (Andrew's monotone chain); points outside it are rejected with one cross
   product per hull edge.
3. **Exact test.** The even-odd crossing rule over every ring, so holes are
   excluded. For large polygons the edges are bucketed into horizontal bands
   (about eight edges per band, at most 4096 bands): only the edges of the band
   containing the point's latitude can cross its horizontal ray, which makes the
   test cost roughly constant instead of linear in the number of vertices.

Containment is decided in the plane of the coordinates for both reference
systems, as in GeoJSON and shapely: polygon edges are straight lines in longitude
/ latitude. A point exactly on an edge may be counted on either side. Polygons
crossing the antimeridian must be split (as RFC 7946 recommends).

With ``mode="first"`` the feature is the region of the containing polygon that
comes first in the layer, a categorical feature whose categories are the distinct
ids in order of first appearance; outside every polygon it is missing, so trees
learn where such points go. With ``mode="all"`` each region gets a 0/1 feature, so
overlapping regions are all visible to the trees.

Distances: branch-and-bound over segments
-----------------------------------------

A ``distance`` or ``nearest`` layer is decomposed into segments (a point is a segment of length
zero; polygon rings are closed), indexed by the same hierarchy, and polygon
interiors are indexed as regions (the distance is zero inside). The nearest
segment is found best-first: nodes are expanded in order of a lower bound of the
distance to anything inside their box, and the search stops when the bound
exceeds the best exact distance found. Nodes whose bound *equals* the best
distance are still expanded, so that among segments at the same distance the
first one (segments are stored in geometry order) wins whatever the traversal
order: ``nearest`` then reports the first nearest geometry, deterministically.
Inside a polygon it reports the first containing polygon. A layer listing both
``nearest`` and ``distance`` runs this search once per point and reads both
results from it; a layer with ``region`` and a nearest-geometry calcer builds both
indexes over the same stored geometries.

``crs="planar"``
   Boxes are 2-D; the bound is the Euclidean distance to the box and the exact
   distance is the point-to-segment distance.

``crs="wgs84"``
   Coordinates are lifted to unit vectors on the sphere and segments are
   great-circle arcs. An arc of angle θ lies within its chord's box grown by the
   sagitta ``1 - cos(θ / 2)``, so the Euclidean distance ``c`` from the point to
   that 3-D box bounds the chord to any point of the arc, and ``2 asin(c / 2)``
   bounds the angle. The exact distance to an arc is the cross-track angle
   ``asin(|p · n|)`` when the projection of ``p`` on the arc's great circle (with
   unit normal ``n``) falls inside the arc, else the angle to the nearest
   endpoint. Angles are converted to metres with the mean Earth radius
   (6 371 008.8 m). The great-circle arc and the straight longitude / latitude
   line of a 1 km east-west segment differ by about 2 cm at mid-latitudes; the gap
   grows with the square of the length (about 0.5 m for 5 km).

Both bounds are exact lower bounds, so the result is the exact minimum over all
segments, independent of the index layout and of the number of threads (rows are
processed independently and collected in order).
