# Terrain shading of glacier elevation bands: how much of the downward shortwave and longwave a band's glacier
# surface receives relative to the unobstructed horizontal surface the reanalysis forcing describes.
#
# For every glacier cell of a DEM, two geometric quantities:
#
# - the direct-beam factor for a sun at elevation `e` and azimuth `a`: `cos i / sin e` when the cell is lit
#   (the sun above the cell's horizon in that azimuth) and 0 when it is in a cast shadow, with `i` the
#   incidence angle on the cell's sloping surface;
# - the sky-view factor, the share of the isotropic diffuse sky the cell sees past its horizon,
#   `⟨cos² h(φ)⟩` over azimuths `φ` for horizon elevation angles `h ≥ 0`.
#
# Both are averaged over a band's glacier cells, the beam factor on a grid of sun positions, so a run looks it up
# at each step's own sun. The forcing is then adjusted (`apply_terrain_shading`):
#
#   SW↓ = (SW↓ − SW↓_diffuse) · beam(e, a) + SW↓_diffuse · sky_view
#   LW↓ = sky_view · LW↓ + (1 − sky_view) · σ T_air⁴
#
# the terrain filling the hidden sky emitting as a black body at the air temperature. Terrain-reflected
# shortwave is not included.

"""
    TerrainShading

Per-band terrain factors of one tile (see [`terrain_shading`](@ref)):

- `band_lo` [m]: lower edge of each 100 m band;
- `n_cells`: glacier DEM cells behind each band's factors;
- `sky_view`: each band's area-mean sky-view factor, in (0, 1];
- `sun_elevation` [deg], `sun_azimuth` [deg, clockwise from north]: the grid of sun positions, bin centres;
- `beam`: `(sun_elevation, sun_azimuth, band)` area-mean direct-beam factor, ≥ 0;
- `resolution_m`, `horizon_distance_m`: the DEM cell size and the horizon search distance used.
"""
struct TerrainShading
    band_lo::Vector{Int}
    n_cells::Vector{Int}
    sky_view::Vector{Float64}
    sun_elevation::Vector{Float64}
    sun_azimuth::Vector{Float64}
    beam::Array{Float64,3}
    resolution_m::Float64
    horizon_distance_m::Float64
end

"""Sun-elevation bin width [deg] of [`terrain_shading`](@ref)'s beam-factor grid."""
const TERRAIN_SUN_ELEVATION_STEP = 4.0
"""Sun-azimuth bin width [deg] of the beam-factor grid and of the horizon search."""
const TERRAIN_AZIMUTH_STEP = 10.0
"""Fewest glacier DEM cells a band needs for factors of its own."""
const TERRAIN_MIN_CELLS = 5
const _STEFAN_BOLTZMANN = 5.670374419e-8

# Horizon elevation angle [rad] at cell (i, j) of `Z` along azimuth `az` [rad, clockwise from north], searched to
# `maxd` metres with a step that grows with distance. `ysign` is +1 when the second index runs north.
function _horizon_angle(Z, i, j, az, dx, dy, ysign, maxd)
    nx, ny = size(Z)
    ex, ey = sin(az), cos(az)
    z0 = Z[i, j]
    step = min(dx, dy)
    tmax = -Inf
    d = step
    while d <= maxd
        ii = i + round(Int, ex * d / dx)
        jj = j + round(Int, ysign * ey * d / dy)
        (1 <= ii <= nx && 1 <= jj <= ny) || break
        z = Z[ii, jj]
        isfinite(z) && (tmax = max(tmax, (z - z0) / d))
        d += step * (d < 2000 ? 1 : d < 8000 ? 2 : 4)
    end
    return tmax == -Inf ? 0.0 : atan(tmax)
end

"""
    terrain_shading(Z, glacier; dx, dy, ysign = -1, horizon_distance_m = 25_000.0,
                    band_edges) -> TerrainShading

Per-band terrain factors from the DEM `Z` [m] (`(x, y)` index order, NaN outside the data) and a same-size
Boolean `glacier` mask of the cells to average over (the tile's own glacier cells; the DEM may extend beyond the
tile so that its surroundings cast shadows into it). `dx`, `dy` [m] are the cell sizes; `ysign` is −1 when the
second index runs from north to south, as GeoTIFFs store it. A cell belongs to the band of `band_edges` holding
its elevation; bands with fewer than [`TERRAIN_MIN_CELLS`](@ref) cells are left out. Threaded over cells.
"""
function terrain_shading(Z::AbstractMatrix{<:Real}, glacier::AbstractMatrix{Bool};
                         dx::Real, dy::Real, ysign::Integer = -1, horizon_distance_m::Real = 25_000.0,
                         band_edges::AbstractVector{<:Integer})
    size(Z) == size(glacier) || throw(DimensionMismatch("Z is $(size(Z)) but glacier is $(size(glacier))"))
    (dx > 0 && dy > 0) || throw(ArgumentError("cell sizes must be positive, got dx = $dx, dy = $dy"))
    ysign in (-1, 1) || throw(ArgumentError("ysign must be -1 or 1, got $ysign"))
    issorted(band_edges) || throw(ArgumentError("band_edges must be sorted"))
    Zf = Float64.(Z)
    nx, ny = size(Zf)
    cells = [c for c in CartesianIndices(Zf) if glacier[c] && isfinite(Zf[c])]
    azh = collect((0:TERRAIN_AZIMUTH_STEP:(360 - TERRAIN_AZIMUTH_STEP)) .+ TERRAIN_AZIMUTH_STEP / 2)
    elev = collect((TERRAIN_SUN_ELEVATION_STEP / 2):TERRAIN_SUN_ELEVATION_STEP:90)
    nb = length(band_edges) - 1
    band_of = [searchsortedlast(band_edges, Zf[c]) for c in cells]
    nthr = Threads.maxthreadid()
    svf_sum = [zeros(nb) for _ in 1:nthr]; n_sum = [zeros(Int, nb) for _ in 1:nthr]
    beam_sum = [zeros(length(elev), length(azh), nb) for _ in 1:nthr]
    sun = [(sind(e) , cosd(e) * sind(a), cosd(e) * cosd(a)) for e in elev, a in azh]   # (up, east, north)
    Threads.@threads :dynamic for k in eachindex(cells)
        b = band_of[k]
        1 <= b <= nb || continue
        i, j = Tuple(cells[k])
        h = [_horizon_angle(Zf, i, j, deg2rad(a), dx, dy, ysign, horizon_distance_m) for a in azh]
        # Surface normal from central differences (east, north, up).
        i1, i2 = max(i - 1, 1), min(i + 1, nx); j1, j2 = max(j - 1, 1), min(j + 1, ny)
        gx = (Zf[i2, j] - Zf[i1, j]) / ((i2 - i1) * dx)
        gy = ysign * (Zf[i, j2] - Zf[i, j1]) / ((j2 - j1) * dy)
        (isfinite(gx) && isfinite(gy)) || (gx = 0.0; gy = 0.0)
        r = sqrt(gx^2 + gy^2 + 1)
        ne, nn, nu = -gx / r, -gy / r, 1 / r
        t = Threads.threadid()
        svf_sum[t][b] += sum(cos(max(x, 0.0))^2 for x in h) / length(h)
        n_sum[t][b] += 1
        B = beam_sum[t]
        for ia in eachindex(azh), ie in eachindex(elev)
            su, se, sn = sun[ie, ia]
            deg2rad(elev[ie]) > h[ia] || continue
            cosi = ne * se + nn * sn + nu * su
            cosi > 0 && (B[ie, ia, b] += cosi / su)
        end
    end
    n = reduce(+, n_sum); svf = reduce(+, svf_sum); beam = reduce(+, beam_sum)
    keep = findall(>=(TERRAIN_MIN_CELLS), n)
    return TerrainShading(collect(Int, band_edges[keep]), n[keep], svf[keep] ./ n[keep], elev, azh,
                          beam[:, :, keep] ./ reshape(n[keep], 1, 1, :), Float64(min(dx, dy)),
                          Float64(horizon_distance_m))
end

# Sun azimuth [deg clockwise from north] and elevation [deg] at the midpoint of the step ending at `t`.
function _sun_position(latitude, longitude, t::DateTime, step)
    tm = t - Millisecond(round(Int, Dates.value(Millisecond(step)) / 2))
    δ, E = GEMB_ClimateForcing.solar_declination(tm), GEMB_ClimateForcing.equation_of_time(tm)
    ω = GEMB_ClimateForcing._hour_angle(tm, longitude, E)
    φ = deg2rad(latitude); d = deg2rad(δ)
    se = sin(φ) * sin(d) + cos(φ) * cos(d) * cos(ω)
    e = asind(clamp(se, -1.0, 1.0))
    az = mod(rad2deg(atan(sin(ω), cos(ω) * sin(φ) - tan(d) * cos(φ))) + 180, 360)
    return az, e
end

# Bilinear in elevation, nearest in azimuth, of one band's beam-factor grid.
function _beam_lookup(ts::TerrainShading, band::Int, e, az)
    el = ts.sun_elevation
    e <= 0 && return 0.0
    ia = mod1(floor(Int, az / TERRAIN_AZIMUTH_STEP) + 1, length(ts.sun_azimuth))
    e <= el[1] && return ts.beam[1, ia, band]
    e >= el[end] && return ts.beam[end, ia, band]
    k = searchsortedlast(el, e); w = (e - el[k]) / (el[k + 1] - el[k])
    return (1 - w) * ts.beam[k, ia, band] + w * ts.beam[k + 1, ia, band]
end

"""
    terrain_band_index(ts::TerrainShading, band_lo) -> Int

The row of `ts` for the band with lower edge `band_lo`, or the nearest band with factors of its own when that
band has too few cells. Throws when `ts` has no bands.
"""
function terrain_band_index(ts::TerrainShading, band_lo::Real)
    isempty(ts.band_lo) && throw(ArgumentError("the terrain shading has no bands"))
    return argmin(abs.(ts.band_lo .- band_lo))
end

"""
    apply_terrain_shading(forcing::DimStack, ts::TerrainShading, band_lo; latitude, longitude) -> DimStack

`forcing` with `shortwave_downward`, `shortwave_downward_diffuse` (when present) and `longwave_downward`
adjusted for the terrain of the band at `band_lo` (see the module notes). The direct part is
`shortwave_downward − shortwave_downward_diffuse`; a forcing without a diffuse layer is taken as all direct.
Each step's sun is at the midpoint of its accumulation interval.
"""
function apply_terrain_shading(forcing::DimStack, ts::TerrainShading, band_lo::Real; latitude::Real,
                               longitude::Real)
    b = terrain_band_index(ts, band_lo)
    svf = ts.sky_view[b]
    times = collect(lookup(forcing, Ti))
    length(times) >= 2 || throw(ArgumentError("terrain shading needs at least two forcing steps"))
    step = times[2] - times[1]
    sw = Vector{Float64}(parent(forcing[:shortwave_downward]))
    has_dif = :shortwave_downward_diffuse in keys(forcing)
    dif = has_dif ? Vector{Float64}(parent(forcing[:shortwave_downward_diffuse])) : zeros(length(sw))
    lw = Vector{Float64}(parent(forcing[:longwave_downward]))
    ta = Vector{Float64}(parent(forcing[:temperature_air]))
    sw_new = similar(sw)
    for k in eachindex(times)
        if sw[k] <= 0
            sw_new[k] = 0.0
            continue
        end
        az, e = _sun_position(latitude, longitude, times[k], step)
        sw_new[k] = max(sw[k] - dif[k], 0.0) * _beam_lookup(ts, b, e, az) + min(dif[k], sw[k]) * svf
    end
    out = _with_layer(forcing, :shortwave_downward, sw_new)
    has_dif && (out = _with_layer(out, :shortwave_downward_diffuse, min.(dif, sw) .* svf))
    return _with_layer(out, :longwave_downward, svf .* lw .+ (1 - svf) .* _STEFAN_BOLTZMANN .* ta .^ 4)
end

"""
    write_terrain_shading(path, tiles::AbstractDict{String,TerrainShading})

Write per-tile terrain factors to a NetCDF file, one group per tile (`read_terrain_shading`).
"""
function write_terrain_shading(path::AbstractString, tiles::AbstractDict{<:AbstractString,TerrainShading})
    NCDatasets.NCDataset(path, "c") do ds
        ds.attrib["title"] = "Terrain shading factors of glacier elevation bands"
        ds.attrib["method"] = "cast shadows along the sun azimuth and local slope incidence on DEM glacier cells; " *
                              "sky-view factor mean cos^2 of the horizon angle"
        for (name, ts) in tiles
            g = NCDatasets.defGroup(ds, String(name))
            NCDatasets.defDim(g, "band", length(ts.band_lo))
            NCDatasets.defDim(g, "sun_elevation", length(ts.sun_elevation))
            NCDatasets.defDim(g, "sun_azimuth", length(ts.sun_azimuth))
            g.attrib["resolution_m"] = ts.resolution_m
            g.attrib["horizon_distance_m"] = ts.horizon_distance_m
            NCDatasets.defVar(g, "band_lo", Int32.(ts.band_lo), ("band",))
            NCDatasets.defVar(g, "n_cells", Int32.(ts.n_cells), ("band",))
            NCDatasets.defVar(g, "sky_view", ts.sky_view, ("band",))
            NCDatasets.defVar(g, "sun_elevation", ts.sun_elevation, ("sun_elevation",))
            NCDatasets.defVar(g, "sun_azimuth", ts.sun_azimuth, ("sun_azimuth",))
            NCDatasets.defVar(g, "beam", Float32.(ts.beam), ("sun_elevation", "sun_azimuth", "band"))
        end
    end
    return path
end

"""
    read_terrain_shading(path, tile_name) -> Union{TerrainShading, Nothing}

The terrain factors of `tile_name` (with or without `.nc`) from a file of [`write_terrain_shading`](@ref), or
`nothing` when the file has no group for it.
"""
function read_terrain_shading(path::AbstractString, tile_name::AbstractString)
    name = replace(basename(tile_name), r"\.nc$" => "")
    NCDatasets.NCDataset(path) do ds
        haskey(ds.group, name) || return nothing
        g = ds.group[name]
        TerrainShading(Int.(g["band_lo"][:]), Int.(g["n_cells"][:]), Float64.(g["sky_view"][:]),
                       Float64.(g["sun_elevation"][:]), Float64.(g["sun_azimuth"][:]), Float64.(g["beam"][:, :, :]),
                       Float64(g.attrib["resolution_m"]), Float64(g.attrib["horizon_distance_m"]))
    end
end
