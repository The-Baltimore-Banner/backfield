# Boundary containment: why there is no distance tolerance

Containment search asks whether a location lies inside a stored boundary, such as a city or a county. This note records a measurement of how two independently drawn boundary maps disagree, and the design decision that follows from it.

## Decision

Containment uses no distance tolerance. The boundary store and the polygon containment search are not built yet. This section states the design they follow.

- A point, or a shape with no boundary link, is tested exactly against the stored polygon (`ST_CoveredBy` with no buffer).
- A boundary is linked to its parent once, at load time. The parent is the unit that holds the largest share of the boundary's area. The boundary row stores how the parent was chosen and that share.
- A location linked to a stored boundary matches that boundary and each ancestor in its stored parent chain.
- The loader prints every link whose share is below 100%, worst first, so that a person reviews the cases that the rule decided.

## Why not a buffer

The first plan widened the search polygon by a fixed distance, then tested `ST_CoveredBy`. The buffer was meant to absorb the drawing differences between two maps of the same line. It was set to 30 m from one pair of maps. A second pair did not confirm it:

| Pair | Neighborhoods | Fail at 0 m | 10 m | 20 m | 30 m | 40 m | 50 m | 100 m |
|---|---|---|---|---|---|---|---|---|
| Baltimore City NSA against TIGER place `2404000` | 279 (65 on the city line) | 36 | – | 7 | 0 | – | – | – |
| Salisbury neighborhoods against TIGER place `2469925` | 105 | 79 | 11 | 4 | 2 | 1 | 1 | 0 |

A dash means that the value was not measured for that pair.

In Salisbury, the two failures at 30 m differ in kind:

- Eastern Rt 50 Corridor reaches 31.6 m outside the city line, in thin slivers. This is a drawing difference, a little larger than the worst Baltimore case (26.6 m).
- Jersey Crossroads reaches 74.0 m outside, along a strip about 20 m wide. This is a real shape difference, such as a road right-of-way. It is still 98.6% inside the city.

A buffer has three problems:

1. Its size depends on the city that was measured. A third map can need a different value.
2. It also moves the line for every point. With a 40 m buffer, an address 35 m outside a city matches a search for that city.
3. It decides silently at query time. Nobody sees which locations it let in or kept out.

Share of area measures the question that membership asks, which is whether most of the shape is inside. In Salisbury, the largest share outside the city is 1.41% (Tide Mill), whose edge never reaches 20 m out. Distance and area rank the cases differently. Computing the share once at load time keeps that cost out of search, and it gives a reviewable list.

TIGER/Line cities, counties, and states come from one Census database, so they are expected to nest exactly. A city that crosses a county line is linked to the county with the larger share and appears on the review list.

## Method

Inputs for the Salisbury pair, retrieved on 2026-12-17:

- Salisbury neighborhoods: City of Salisbury GIS, `https://gis.salisbury.md/host/rest/services/Hosted/Neighborhoods/FeatureServer/35`. 105 features (the count endpoint also returns 105), all valid, last edited 2021-09-02. Requested as GeoJSON in NAD83 (`outSR=4269`). The geometry is not stored in this repository.
- 2026 TIGER/Line places for Maryland, `tl_2026_24_place.zip`: the feature with `NAME = 'Salisbury'`, `Salisbury city`, GEOID `2469925`, a valid MultiPolygon.

Both layers were transformed to Maryland State Plane meters (EPSG:26985), which is the native projection of the Salisbury layer. The queries ran in PostGIS 3.7 inside a transaction that was rolled back.

Method 1, the containment test with a buffer:

```sql
SELECT d AS tolerance_m,
       count(*) FILTER (WHERE NOT ST_CoveredBy(n.geom, ST_Buffer(c.geom, d))) AS fail_count,
       count(*) AS total
FROM nbhd n, city c, unnest(ARRAY[0,10,20,30,40,50,100,250]) AS d
GROUP BY d ORDER BY d;
```

Method 2, the check: the boundary of each neighborhood is sampled every 1 m, and the farthest sample outside the city is its distance. A neighborhood fails at `d` when that distance is greater than `d`.

```sql
CREATE TEMP TABLE dens AS
SELECT n.oid, n.name, max(ST_Distance(p.geom, c.geom)) AS max_out_m
FROM nbhd n CROSS JOIN city c
CROSS JOIN LATERAL ST_DumpPoints(ST_Segmentize(ST_Boundary(n.geom), 1)) p
GROUP BY 1, 2;

SELECT d AS tolerance_m, count(*) FILTER (WHERE max_out_m > d) AS fail_count
FROM dens, unnest(ARRAY[0,10,20,30,40,50,75,100]) d GROUP BY d ORDER BY d;
```

Both methods give the same count at each tolerance. A third check, which used only the vertices of each neighborhood without sampling the edges, undercounted (77, 9, and 2 at 0, 10, and 20 m). An edge can cross outside the city between two vertices that are inside it. A buffer with `quad_segs=64` gives the same result at 20 m as the default.

Share of area outside the city:

```sql
SELECT name, 100 * ST_Area(ST_Difference(n.geom, c.geom)) / ST_Area(n.geom) AS pct_outside
FROM nbhd n, city c ORDER BY 2 DESC;
```

The Baltimore figures come from the earlier measurement: the 2020 Neighborhood Statistical Areas (Open Baltimore, `Neighborhood_NSA`, 279 features) against the 2026 TIGER/Line place `Baltimore`, in a local projection. Of the 65 neighborhoods on the city line, 36 have a vertex outside the city. No outside vertex is more than 26.6 m from the line. The median is 5.7 m.
