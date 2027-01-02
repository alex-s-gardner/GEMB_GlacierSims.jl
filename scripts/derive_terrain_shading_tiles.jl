# Terrain shading factors for every 2° glacier tile (`terrain_shading`), written to one NetCDF file with a
# group per tile that the tile sweep reads through `TERRAIN_TABLE`.
#
# Per tile: the Copernicus GLO-30 DEM over the tile and `PAD` degrees around it (so the surrounding relief casts
# shadows into the tile) is block-averaged to `RESOLUTION_ARCSEC` (3″, about 90 m); the tile's RGI 7.0 glacier
# cells are rasterized on that grid at cell centres, and each cell's elevation places it in a 100 m band.
# Every tile is written as it finishes to `<out>.d/<tile>.nc` (a file holding no group when the tile has no glacier
# cells), and tiles already there are skipped, so the run resumes after an interruption; `<out>` gathers them at the end.
#
#   julia --project=. -t 48 scripts/derive_terrain_shading_tiles.jl <dem archive> <rgi7 gpkg> <tiles.txt> <out.nc>
#
# `<dem archive>` is a local mirror of the copernicus-dem-30m bucket (holding tileList.txt); `<tiles.txt>` one
# tile name per line (e.g. N34_E076).
using GEMB_GlacierSims, Rasters, GeoDataFrames, Dates
import GeoInterface as GI
dem_root, rgi_path, tiles_path, out = ARGS
const PAD = parse(Float64, get(ENV, "PAD", "0.3"))
const RESOLUTION_ARCSEC = parse(Int, get(ENV, "RESOLUTION_ARCSEC", "3"))
const HORIZON_M = parse(Float64, get(ENV, "HORIZON_DISTANCE_M", "25000"))
const BAND = 100
say(x...) = (println(Dates.format(now(), "HH:MM:SS"), " ", x...); flush(stdout))

tiles = filter(!isempty, strip.(readlines(tiles_path)))
parts = out * ".d"; mkpath(parts)
todo = filter(t -> !isfile(joinpath(parts, t * ".nc")), tiles)
say(length(tiles), " tiles, ", length(todo), " to do")

corner(t) = ((t[1] == 'S' ? -1 : 1) * parse(Int, t[2:3]), (t[5] == 'W' ? -1 : 1) * parse(Int, t[6:8]))

# Every outline and its extent, read once; a tile takes the outlines whose extent meets it.
say("reading RGI 7.0")
rgi = GeoDataFrames.read(rgi_path)
gcol = first(GI.geometrycolumns(rgi))
geoms = rgi[!, gcol]
exts = map(g -> (e = GI.extent(g); e === nothing ? GI.extent(GI.trait(g), g) : e), geoms)
say(length(geoms), " outlines")

for t in todo
    t0 = time()
    la, lo = corner(t)
    # The padding is clipped at ±180° and ±90°: tiles on the antimeridian take their shadows from one side only.
    ext = Rasters.Extents.Extent(X = (max(lo - PAD, -180.0), min(lo + 2 + PAD, 180.0)),
                                 Y = (max(la - PAD, -90.0), min(la + 2 + PAD, 90.0)))
    sel = [k for k in eachindex(geoms) if exts[k].X[2] >= lo && exts[k].X[1] <= lo + 2 &&
           exts[k].Y[2] >= la && exts[k].Y[1] <= la + 2]
    if isempty(sel)
        say(t, ": no outlines, skipped"); write_terrain_shading(joinpath(parts, t * ".nc"), Dict{String,TerrainShading}()); continue
    end
    dem = try
        copernicus_dem_archive(dem_root, ext)
    catch e
        e isa ArgumentError && occursin("No Copernicus DEM tiles", e.msg) || rethrow()
        say(t, ": no DEM, skipped"); write_terrain_shading(joinpath(parts, t * ".nc"), Dict{String,TerrainShading}()); continue
    end
    f = max(1, round(Int, RESOLUTION_ARCSEC / 1))            # GLO-30 is 1″ in latitude
    d = Rasters.aggregate(Rasters.mean, read(dem), (X(f), Y(f)); skipmissingval = true)
    d = Rasters.replace_missing(d, NaN32)
    mask = Rasters.rasterize(last, geoms[sel]; to = d, fill = true, missingval = false, boundary = :center,
                             shape = :polygon, threaded = false, progress = false)
    xs = lookup(d, X); ys = lookup(d, Y)
    intile = [(lo <= xs[i] < lo + 2) && (la <= ys[j] < la + 2) for i in eachindex(xs), j in eachindex(ys)]
    glacier = parent(mask) .& intile
    Z = Float64.(parent(d))
    ysign = ys[2] < ys[1] ? -1 : 1
    dx = abs(xs[2] - xs[1]) * 111_195 * cosd(la + 1); dy = abs(ys[2] - ys[1]) * 111_195
    z = Z[glacier .& isfinite.(Z)]
    if isempty(z)
        say(t, ": no glacier cells on the DEM, skipped"); write_terrain_shading(joinpath(parts, t * ".nc"), Dict{String,TerrainShading}()); continue
    end
    edges = (fld(floor(Int, minimum(z)), BAND) * BAND):BAND:(fld(ceil(Int, maximum(z)), BAND) * BAND + BAND)
    ts = terrain_shading(Z, glacier; dx, dy, ysign, horizon_distance_m = HORIZON_M, band_edges = edges)
    write_terrain_shading(joinpath(parts, t * ".nc"), Dict(t => ts))
    say(t, ": ", sum(ts.n_cells), " cells, ", length(ts.band_lo), " bands, sky view ",
        round(sum(ts.sky_view .* ts.n_cells) / sum(ts.n_cells); digits = 3), ", ", round(Int, time() - t0), " s")
end

done = Dict{String,TerrainShading}()
for t in tiles
    x = read_terrain_shading(joinpath(parts, t * ".nc"), t)
    x === nothing || (done[t] = x)
end
write_terrain_shading(out, done)
say("TERRAIN_DONE ", length(done), " tiles -> ", out)
