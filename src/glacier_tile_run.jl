"""
GEMB driver for the elevation bands of a 2° tile.

Where [`gemb_glacier_cell`](@ref) runs one reanalysis grid cell's own hypsometry on that cell's forcing,
this runs a whole tile's hypsometry on glacier-area weighted forcing pooled across the tile's cells. The
two differ in what a band's climate is: per cell it is that cell's forcing lapsed to the bin center with
one scalar `k`; per tile it is the area-weighted mean over every cell holding ice in the band, each
lapsed from its own reanalysis surface with a time-varying rate and decoupled with a `k` evaluated at
that band ([`elevation_interval_forcing`](@ref)).

The band forcing arrives already at the band and already decoupled, so nothing here adjusts elevation or
applies `k` again — only the prescribed temperature offset and precipitation scaling, which are the
perturbation grid the downstream fit against altimetry searches.

Output is surface height change per band and volume change for the tile, not just mass fluxes, because
that is what an altimeter measures. See [`surface_height_change`](@ref) for the identity that produces it
and why it is not interchangeable with surface mass balance.
"""

# The GEMB mass fluxes carried through to per-tile totals. `blowing_snow` joins `CELL_MASS_VARIABLES`
# here because the height budget accounts for it (`height_change_components`) and a tile total that
# omitted it would not reconcile with the tile's own dh.
const TILE_MASS_VARIABLES = (CELL_MASS_VARIABLES..., :blowing_snow)

# The per-band series a tile run keeps, over and above the mass fluxes: surface height change and its
# decomposition. `total` is the quantity to compare against altimetry; the rest say which term produced
# it, and `residual` is the numerical check that they add up.
const TILE_HEIGHT_VARIABLES = (:dh, :dh_mass, :dh_water, :dh_firn, :dh_residual,
                               :firn_air_content)

# GEMB's count of the cell-steps at which its thermal solve froze a wet cell's water itself, and the
# water frozen there (GEMB's `refreeze_thermal`, `refreeze_thermal_count`). Per-band interval sums
# like the mass fluxes, but without tile totals: the mass is already part of `refreeze`, and a count
# has no area-weighted total. The tile reduces them to the `refreeze_thermal_*` attributes of
# [`_refreeze_thermal_summary`](@ref).
const TILE_DIAGNOSTIC_VARIABLES = (:refreeze_thermal, :refreeze_thermal_count)

# Largest fraction of a tile's ice, by default, that may go unmodelled before
# [`gemb_glacier_tile`](@ref) refuses the tile (see its `lost_area_fraction_maximum` keyword). Coastal
# and island tiles lose ice wherever ERA5-Land has no land cell within the donor distance, and summit
# bands where the adjusted forcing fails validation; at 10 % such a tile runs the ice it can model and
# records the rest, while a tile mostly without forcing is still refused.
const LOST_AREA_FRACTION_MAXIMUM = 0.10

# Why an elevation interval holding ice was not modelled, as stored in a tile file's
# `dropped_band_causes`. The codes are what the file holds; the meanings are written beside them.
const DROPPED_BAND_CAUSES = (:without_forcing, :failed_validation, :not_modelled)
function dropped_band_cause_code(cause::Symbol)
    code = findfirst(==(cause), DROPPED_BAND_CAUSES)
    code === nothing && throw(ArgumentError(
        "unknown dropped-band cause :$cause; expected one of $(DROPPED_BAND_CAUSES)"))
    return code
end

"""
    GlacierTileRun

Result of [`gemb_glacier_tile`](@ref) for one 2° tile.

- `bands`: the elevation bands run, ascending, each `(; lo, hi, center, area, n_cells)` with `area` in
  km². `sum(area)` is the total glacier area of the tile's cells whose forcing was usable.
- `delta_temperatures`, `precipitation_scalings`: the perturbation axes.
- `time`: the output time axis, shared by every series.
- `bands_series`: `Symbol => Array{Float64,4}` indexed `(time, band, delta_temperature,
  precipitation_scaling)`. Keys are [`TILE_MASS_VARIABLES`](@ref) in kg m-2 and
  [`TILE_HEIGHT_VARIABLES`](@ref) in m. Band-resolved because that is the resolution the altimetry
  `dh` is binned at, so a comparison needs no further reduction.
- `totals`: `Symbol => Array{Float64,3}` indexed `(time, delta_temperature,
  precipitation_scaling)`, area-weighted over bands. `:dv` is volume change in km³ of ice equivalent
  and `:fac` firn air volume in km³; every mass key is in Gt. Volume comes from the height change and
  mass from the fluxes — never one from the other, since height carries the firn compaction term.
- `profiles`: `Array{Union{Nothing,DimStack},3}` indexed `(band, delta_temperature,
  precipitation_scaling)`, the final firn column of each run, for restart.
- `run_provenance`: `String => Array{Float64,3}` indexed `(band, delta_temperature,
  precipitation_scaling)`, the numeric `spinup_*`/`climatology_*` outcome of each run. Every column
  spins up on its own, so these differ across the grid by more than an order of magnitude and no scalar
  stands for the tile. `NaN` where a run produced no output or did not record the key. Booleans are
  stored as `0.0`/`1.0`.
- `provenance`: the tile-level aggregates, the `spinup_*`/`climatology_*` keys that are constant across
  runs, and `spinup_converged` reduced with `all` — plus the downscaling settings and per-band parameter
  source counts.
- `parameters`: the settings that define how the tile was run, checked against on restart.
"""
struct GlacierTileRun
    index::Tuple{Int,Int}
    name::String
    geotile_id::String
    bounds::NamedTuple{(:lon_min, :lon_max, :lat_min, :lat_max),NTuple{4,Float64}}
    n_cells_core::Int
    n_cells_used::Int
    bands::Vector{@NamedTuple{lo::Int, hi::Int, center::Float64, area::Float64, n_cells::Int}}
    delta_temperatures::Vector{Float64}
    precipitation_scalings::Vector{Float64}
    time::Vector{DateTime}
    bands_series::Dict{Symbol,Array{Float64,4}}
    totals::Dict{Symbol,Array{Float64,3}}
    profiles::Array{Union{Nothing,DimStack},3}
    band_provenance::Vector{Dict{String,Any}}
    run_provenance::Dict{String,Array{Float64,3}}
    parameters::Dict{String,Any}
    provenance::Dict{String,Any}
end

Base.show(io::IO, r::GlacierTileRun) = print(io,
    "GlacierTileRun(", r.name, ", ", length(r.bands), " bands, ",
    length(r.delta_temperatures), "x", length(r.precipitation_scalings), " perturbations, ",
    length(r.time), " output steps)")

"""
    geotile_id(bounds) -> String
    geotile_id(index, tile_size) -> String

The tile identifier the 2° geotile products use: `"lat[+60+62]lon[-142-140]"`.

Latitude is zero-padded to two digits and longitude to three, each carrying an explicit sign. Written
alongside this package's own [`tile_output_name`](@ref) form so a tile's output joins against those
products without either side parsing the other's filenames.
"""
geotile_id(bounds) = _geotile_id_bounds(bounds.lon_min, bounds.lon_max,
                                       bounds.lat_min, bounds.lat_max)

geotile_id(index, tile_size::Real) =
    _geotile_id_bounds(index[1], index[1] + tile_size, index[2], index[2] + tile_size)

_geotile_id_bounds(lon_min, lon_max, lat_min, lat_max) =
    "lat[" * _signed_degrees(lat_min, 2) * _signed_degrees(lat_max, 2) *
    "]lon[" * _signed_degrees(lon_min, 3) * _signed_degrees(lon_max, 3) * "]"

# `%+03d`-style: an explicit sign then a zero-padded magnitude. The sign is always written, including
# for zero, because that is what the geotile ids on disk do (`lat[+00+02]`).
_signed_degrees(x, digits::Int) =
    (x < 0 ? "-" : "+") * lpad(abs(round(Int, x)), digits, '0')

"""
    gemb_glacier_tile(tile, applied, band_forcing, mp; kwargs...) -> GlacierTileRun

Run GEMB for every elevation band of one tile, over the outer product of `delta_temperatures` and
`precipitation_scalings`, and aggregate to per-tile volume and mass change.

`tile` is an entry from [`downscaling_tiles`](@ref); `applied` the [`AppliedDownscaling`](@ref) its
forcing was built with, carried through for provenance; `band_forcing` an iterable of bands as
[`elevation_interval_forcing`](@ref) yields — each `(; lo, hi, center, area, n_cells, forcing)` with
`metadata["elevation"]` equal to the band center.

Per (band, delta, scaling) the forcing chain is

    cf = initialize_forcing(precipitation_adjust(temperature_adjust(f, delta;
                                                                    hold_precipitation_phase),
                                                 scaling))

with `f = with_snowfall_fraction(band.forcing)` under `precipitation_phase = :jennings2018` and
`f = band.forcing` under `:threshold`.

with the forcing's `black_carbon_snow` and `black_carbon_ice` set to the run's `ModelParameters`
values, which `gemb` requires, and nothing else. The band forcing has already been lapsed to the band
center and decoupled with the band's own `k`, so re-applying either would double-count: lapsing again
would move the forcing off the band it is defined at, and `climate_adjust_for_glacier` would damp the
warm excess a second time. Both adjustments act on the raw band stack and are exact identities at
`delta = 0` / `scaling = 1`, so the unperturbed run is bit-for-bit the plain band forcing.

`precipitation_adjust` scales **total** precipitation, and GEMB partitions it downstream by the band's
snow fraction (or, under `:threshold`, against `mp.rain_temperature_threshold`), so a scaling above 1
raises rain as well as snow. Where the scaling
stands in for snow redistribution and avalanching that is an overstatement, and it is the reason the
published 2° products exclude rain from their aggregates.

# Keywords
- `delta_temperatures = [0.0]`, `precipitation_scalings = [1.0]`: the perturbation grid.
- `precipitation_phase = :jennings2018`: how GEMB splits precipitation into snow and rain.
  `:jennings2018` is a snow fraction from the band's air temperature and relative humidity
  (`with_snowfall_fraction`, the bivariate logistic model of Jennings et al. 2018), computed on the
  band forcing before any temperature offset. `:threshold` is all snow at or below
  `mp.rain_temperature_threshold` and all rain above it.
- `hold_precipitation_phase = (precipitation_phase === :jennings2018)`: under `:jennings2018`, `true`
  keeps the band's unperturbed snow fraction at every temperature offset, so the offset acts on the
  energy balance only; `false` recomputes it from the offset temperature. `:threshold` with `true` is
  refused, the threshold partition having no fraction to hold.

Both are always recorded, as the run parameters `physics_precipitation_phase` and
`physics_precipitation_phase_held`, so tiles run under different partitions are never merged or
calibrated together, and a tile written before the options existed (the threshold partition, with
neither key) does not compare as current against a run that asks for either.
- `spinup_window`: `(start, stop)` the repeating spinup cycle is built from, by
  `SPINUP_CLIMATOLOGY_METHOD` (`:representative`, a block of `SPINUP_CLIMATOLOGY_N_YEARS` real years).
  Whole calendar years; defaults to the first 30 whole calendar years of the band forcing, but a sweep
  should fix it: tying it to the record means extending the record changes the spinup, and an appended
  segment then does not continue the record it is appended to.
- `simulation_years_maximum`: ceiling on the spinup as a span of simulated years, passed to
  `gemb_spinup`, which divides by the measured cycle length to get its own cycle ceiling.
- `convergence_drift_fac = $(SPINUP_DRIFT_FAC)`, `drift_window = $(SPINUP_DRIFT_WINDOW)`: spinup exits
  when the least-squares slope of firn air content against cycle, over the trailing `drift_window`
  cycles, falls below `convergence_drift_fac` metres per *year* (scaled to the cycle internally). Equilibrium is the absence of a trend,
  which a step between consecutive cycles does not measure: a step test passes a column still drifting
  steadily, and fails a settled column whose jitter exceeds it. Converted per band into the mean-density
  drift `gemb_spinup` tests, exactly, because the column depth is pinned
  ([`convergence_density_from_fac`](@ref)). Note `gemb_spinup` cannot judge a slope until it has
  `drift_window` samples and will not exit by abstention, so that is also the minimum cycle count. The
  default is sized for mountain-glacier firn; a dry ice-sheet plateau relaxes more slowly and changes by
  centimetres per year, and needs 1e-4 or tighter with `simulation_years_maximum` raised to match.
- `base_temperature_tolerance = nothing`: under GEMB's zero-flux spin-up base, the largest residual [K]
  between the base temperature and the cycle-mean temperature above it that a converged spin-up may
  carry; `nothing` keeps GEMB's default, and `Inf` leaves the FAC drift as the only exit test.
- `threaded = true`: run the (band × delta × scaling) simulations on all available threads. Each is
  independent, and the area-weighted reduction happens afterwards in a fixed index order, so the
  threaded result is identical to the serial one including bit-for-bit totals.
- `donor_max_distance_km = nothing`: the cap `band_forcing` was built under, recorded in the run
  parameters. It changes nothing here — the substitution happens in
  [`elevation_interval_forcing`](@ref), and these bands no longer know which cells borrowed — but two
  runs under different caps rest on different forcing and must not compare as the same experiment.
- `validation_grid = nothing`: `(delta_temperatures, precipitation_scalings)` a band's forcing must
  also be perturbable to, beyond this run's own grid. A band is run only if every perturbation of
  both grids passes the forcing validator, so a run at a few points of a wider grid — a
  native-resolution run at its calibrated correction — keeps exactly the bands a run over the wider
  grid keeps.
- `restart = nothing`: the value [`read_glacier_tile_restart`](@ref) returns, or `nothing`. Each run
  inherits its saved column and the spinup is skipped; the forcing is trimmed to the steps after the
  saved time, so pass only the new forcing rather than refetching the record. Throws
  [`ForcingUpToDate`](@ref) when fewer than `$(MIN_FORCING_STEPS)` new steps remain, and
  `RestartParameterMismatch` when the saved run parameters disagree with this call's.
- `force_restart = false`: append even across a run-parameter disagreement, warning instead of throwing.
  The record before the seam then does not reflect the new parameters.
- `spinup_seed = nothing`: `i_band -> profile` (or `nothing` to decline), a starting column for the
  cold-spinup branch only -- a band with a `restart` profile uses that and never calls this. Unlike
  `restart`, the seed's own parameters need not match this run's: `gemb_spinup` still runs its full
  convergence loop against the same criteria, so a seed from a different `(ΔT, pscale)` only shortens
  or lengthens the number of cycles to convergence, never changes what it converges to. A band the
  function returns `nothing` for falls back to `initialize_profile`.
- `on_output = nothing`: called as `on_output(output; band, delta, pscale)` with each simulation's full
  output stack, for inspection. Called from inside the task, so with `threaded = true` it runs
  concurrently and in an unspecified order.
- `modelled_intervals = nothing`: the `(lo, hi)` edges of the elevation intervals this run may model,
  or `nothing` for every interval of `applied.bands`. A band outside the set is not run, and its
  interval's ice is counted as dropped (cause `:not_modelled`). A native-resolution run passes the
  bands its reference tile run modelled, so the two runs drop the same intervals.
- `lost_area_fraction_maximum = $(LOST_AREA_FRACTION_MAXIMUM)`: the largest fraction of the tile's
  ice (the hypsometry area of `tile.core` over `applied.bands`) that may go unmodelled. Above it the
  tile throws an `ErrorException` before any GEMB run; at or below it the losses are recorded and
  the run proceeds. Every kind of loss counts toward it (see below).
- `background_black_carbon = nothing`: a regional background snow impurity loading as
  [`background_black_carbon`](@ref) returns it, or `nothing` to run at `mp.black_carbon_snow`. When
  given, every run of the tile uses its `black_carbon_snow` [ppmw] in place of `mp`'s, and the run
  parameters record the region shares, basis, optics, measured loading and source beside
  `model_black_carbon_snow`.
- `effective_black_carbon = nothing`: an effective loading as [`effective_black_carbon`](@ref)
  returns it, used in place of `mp.black_carbon_snow` as `background_black_carbon` is, with its
  variant, region values and table checksum recorded. At most one of the two may be given.
- `station_correction = nothing`: `(; group, wind_group)` of [`era5land_station_correction`](@ref)
  (either may be `nothing`), applied to every band's forcing before the perturbations; see
  [`tile_station_correction`](@ref). Recorded as `forcing_station_correction` and
  `forcing_wind_correction`.
- `albedo_observation = nothing`: [`band_albedo_assimilation`](@ref) of the tile's daily MODIS record,
  or `nothing` for a free run. Each band carries the white-sky observation
  [`band_albedo_observation`](@ref) gives it, as GEMB's `albedo_observed_white_sky` layer, at every
  perturbation; the observation is the same at every temperature offset and precipitation scaling.
  The record and rule are recorded in the run parameters (`albedo_observation*`), and each band's
  source, donor band, pixel count and number of observed days in its provenance.
- `deposition_rate = nothing`: a function of a band (a `band_forcing` element) returning its dry
  impurity deposition rate [ppmw d⁻¹], used as GEMB's `impurity_dry_deposition_rate` for every run of
  the band, its spinup included; or `nothing` to run every band at `mp.impurity_dry_deposition_rate`.
  Each band's rate is recorded in its provenance (`dry_deposition_rate`), and the run parameters say
  that rates were set per band (`impurity_dry_deposition = "per_band"`).
- `terrain = nothing`: the tile's [`TerrainShading`](@ref), or `nothing` to run on the reanalysis's
  unobstructed horizontal surface. Each band's forcing, after its perturbation, is adjusted by
  [`apply_terrain_shading`](@ref) at that band's factors and each step's sun, at the tile centre. Each band's
  sky-view factor and sunlit-weighted mean beam factor are in its provenance (`terrain_sky_view`,
  `terrain_beam_mean`), and the run parameters say terrain shading was applied (`terrain_shading`).
- `debris = nothing`: a function of a band returning `(; fraction, thickness, albedo, albedo_clean)`,
  the band's debris-covered area fraction, the effective thickness of that debris [m], the albedo of
  its surface and the bare-ice albedo of the band's debris-free ice (`NaN` to keep the band's
  `albedo_ice`, which then also stands for the debris-free ice); or `nothing` for debris-free bands.
  A finite `albedo_clean` replaces the band's `albedo_ice` in the clean column, clamped into
  `GEMB_ALBEDO_ICE_RANGE`, since an albedo observed over the whole band darkens with its debris. A band with `fraction > 0` runs a second column,
  GEMB's `lower_boundary = :debris` at that thickness and albedo with its ice at depth held at
  273.15 K or the band's mean air temperature, whichever is lower, beside the clean-ice column, and
  every series of the band is the area-weighted mean `(1 - fraction)·clean + fraction·debris`. A run
  whose clean column spins up to a positive surface mass balance is accumulation area, where debris
  is buried, and runs without the debris column; each run's applied fraction, the band's or 0, is
  the per-run provenance `debris_fraction_applied`. The
  debris column is spun up on the same climatology as the clean one. Its snow uses the clean
  column's snow parameters. Each band's fraction, thickness and debris albedo are in its provenance
  (`debris_fraction`, `debris_thickness`, `debris_albedo`; `bare_ice_albedo` is the clean column's),
  and the run parameters say that debris was set per band
  (`debris = "per_band"`). Restarts are refused: the debris columns are not saved.
- `physics_member = nothing`: the [`physics_member`](@ref) this run is, or `nothing`. When given,
  the run parameters name it (`physics_*`), and the tile throws before any GEMB run unless `mp`, the
  band decoupling rule `applied` was resolved with, and the impurity loading are the ones it names.

Every glacier area of the tile's hypsometry ends up in exactly one of `glacier_area_km2` (modelled),
`dropped_area_km2` and `unrecovered_area_km2`, so `hypsometry_area_km2 = glacier_area_km2 +
dropped_area_km2 + unrecovered_area_km2` up to rounding, and `lost_area_km2 = dropped_area_km2 +
unrecovered_area_km2` is what the threshold is applied to. Dropped ice is a whole interval's ice:

- `:without_forcing`: an interval holding ice that `band_forcing` has no band for, which
  [`elevation_interval_forcing`](@ref) dropped because none of its cells had usable forcing or a
  cell could not be adjusted to it within the range `climate_forcing` validates
  (`intervals_without_forcing_area_km2`);
- `:failed_validation`: a band whose forcing could not be perturbed to every point of the
  perturbation and validation grids (`validation_dropped_area_km2`), counted with the ice inside it
  that no cell could supply forcing for;
- `:not_modelled`: an interval outside `modelled_intervals` (`excluded_area_km2`).

`unrecovered_area_km2` is the ice inside a modelled band that no cell could supply forcing for. The
dropped intervals are listed in the provenance as `dropped_band_centers`, `dropped_band_areas` and
`dropped_band_causes` (codes into `DROPPED_BAND_CAUSES`).

A band whose run produces no output is dropped from the aggregation with a warning rather than
poisoning the tile's totals; a tile where no band produced output throws.
"""
function gemb_glacier_tile(tile, applied::AppliedDownscaling, band_forcing, mp::ModelParameters;
                           delta_temperatures = [0.0],
                           precipitation_scalings = [1.0],
                           spinup_window = nothing,
                           simulation_years_maximum::Real = 1000,
                           convergence_drift_fac = SPINUP_DRIFT_FAC,
                           drift_window::Int = SPINUP_DRIFT_WINDOW,
                           base_temperature_tolerance = nothing,
                           threaded::Bool = true,
                           donor_max_distance_km = nothing,
                           validation_grid = nothing,
                           restart = nothing,
                           force_restart::Bool = false,
                           spinup_seed = nothing,
                           on_output = nothing,
                           modelled_intervals = nothing,
                           lost_area_fraction_maximum::Real = LOST_AREA_FRACTION_MAXIMUM,
                           background_black_carbon = nothing,
                           effective_black_carbon = nothing,
                           physics_member = nothing,
                           precipitation_phase::Symbol = :jennings2018,
                           hold_precipitation_phase::Bool = precipitation_phase === :jennings2018,
                           station_correction = nothing,
                           albedo_observation = nothing,
                           deposition_rate = nothing,
                           debris = nothing,
                           terrain = nothing)
    GEMB_ClimateForcing._check_precipitation_phase(precipitation_phase)
    precipitation_phase === :threshold && hold_precipitation_phase && throw(ArgumentError(
        "hold_precipitation_phase needs precipitation_phase = :jennings2018; the threshold partition " *
        "has no snow fraction to hold"))
    mp = _with_snow_loading(mp, background_black_carbon, effective_black_carbon)
    physics_member === nothing || _assert_physics_member(physics_member, mp, applied,
                                                         background_black_carbon,
                                                         effective_black_carbon)
    0 <= lost_area_fraction_maximum <= 1 || throw(ArgumentError(
        "lost_area_fraction_maximum must be in [0, 1], got $(lost_area_fraction_maximum)"))
    delta_temperatures = collect(Float64, delta_temperatures)
    precipitation_scalings = collect(Float64, precipitation_scalings)
    isempty(delta_temperatures) && throw(ArgumentError("delta_temperatures is empty"))
    isempty(precipitation_scalings) && throw(ArgumentError("precipitation_scalings is empty"))

    # Materialized because every band is visited once per perturbation and the iterator re-streams the
    # tile's cells on each pass. Peak memory is the whole tile's band forcing, which is why the caller
    # controls `elevation_interval_batch`: a full-record sweep should build this in batches and run
    # them, rather than holding sixty bands of hourly forcing at once.
    bands = collect(band_forcing)
    isempty(bands) && throw(ArgumentError(
        "this tile has no populated elevation bands, so there is nothing to run"))

    for band in bands
        forcing_is_complete(band.forcing) || throw(ForcingUnavailable(
            "band $(band.lo)-$(band.hi) m carries incomplete forcing (all-NaN or no reference " *
            "elevation); a NaN in an applied downscaling parameter is the usual cause"))
    end

    # Every loss of ice is counted before any GEMB run, so a tile missing more of its ice than the
    # stated fraction fails before it costs a spinup.
    interval_area = _tile_interval_areas(tile, applied)
    tile_ice_area = sum(interval_area; init = 0.0)
    excluded, bands = _exclude_unmodelled(applied, interval_area, bands, modelled_intervals)
    interval_drops = _intervals_without_bands(applied, interval_area, bands, modelled_intervals)

    union_grid(axis, extra) = sort!(unique!(vcat(axis, collect(Float64, extra))))
    validation_deltas, validation_scalings = validation_grid === nothing ?
        (delta_temperatures, precipitation_scalings) :
        (union_grid(delta_temperatures, validation_grid[1]),
         union_grid(precipitation_scalings, validation_grid[2]))
    if station_correction !== nothing
        bands = [merge(b, (; forcing = era5land_station_correction(b.forcing, station_correction.group;
                                                                   wind_group = station_correction.wind_group)))
                 for b in bands]
    end
    if precipitation_phase === :jennings2018
        bands = [merge(b, (; forcing = with_snowfall_fraction(b.forcing))) for b in bands]
    end
    bands, dropped = _runnable_bands(bands, validation_deltas, validation_scalings;
                                     hold_precipitation_phase)
    isempty(bands) && throw(ForcingUnavailable(
        "no band of this tile could be perturbed into forcing GEMB accepts; the highest bands are " *
        "lapse extrapolations far above every contributing reanalysis surface, and a cold " *
        "perturbation of one can fall outside the range `climate_forcing`'s validator allows"))

    accounting = _lost_area_accounting(bands, excluded, interval_drops, dropped, tile_ice_area)
    if accounting.lost_area_km2 > lost_area_fraction_maximum * tile_ice_area
        error(_lost_area_message(tile, accounting, lost_area_fraction_maximum))
    end

    if deposition_rate !== nothing
        bands = map(bands) do b
            r = Float64(deposition_rate(b))
            (isfinite(r) && r >= 0) || throw(ArgumentError(
                "deposition_rate gave band $(b.lo)-$(b.hi) m a rate of $r; it must be finite and ≥ 0 ppmw d-1"))
            merge(b, (; dry_deposition_rate = r))
        end
    end

    if debris !== nothing
        restart === nothing || throw(ArgumentError(
            "a tile run with debris columns cannot restart: their profiles are not saved"))
        bands = map(bands) do b
            d = debris(b)
            f = Float64(d.fraction)
            0 <= f <= 1 || throw(ArgumentError(
                "debris gave band $(b.lo)-$(b.hi) m a fraction of $f; it must be in [0, 1]"))
            f == 0 && return merge(b, (; debris_fraction = 0.0, debris_thickness = 0.0,
                                       debris_albedo = NaN))
            ac = Float64(d.albedo_clean)
            isfinite(ac) && (b = merge(b, (; albedo_ice = clamp(ac, GEMB_ALBEDO_ICE_RANGE...))))
            h = Float64(d.thickness); a = Float64(d.albedo)
            (isfinite(h) && h > 0) || throw(ArgumentError(
                "debris gave band $(b.lo)-$(b.hi) m a fraction of $f but a thickness of $h m"))
            (isfinite(a) && 0 < a < 1) || throw(ArgumentError(
                "debris gave band $(b.lo)-$(b.hi) m an albedo of $a"))
            merge(b, (; debris_fraction = f, debris_thickness = h, debris_albedo = a))
        end
    end

    n_band = length(bands)
    n_dt = length(delta_temperatures)
    n_ps = length(precipitation_scalings)

    window = spinup_window === nothing ?
             _default_spinup_window(first(bands).forcing) : spinup_window
    parameters = tile_run_parameters(mp, applied; spinup_window = window, simulation_years_maximum,
                                     convergence_drift_fac, drift_window, base_temperature_tolerance,
                                     donor_max_distance_km,
                                     climatology_method = SPINUP_CLIMATOLOGY_METHOD,
                                     climatology_n_years = SPINUP_CLIMATOLOGY_N_YEARS,
                                     background_black_carbon, effective_black_carbon,
                                     physics_member, precipitation_phase, hold_precipitation_phase,
                                     station_correction, albedo_observation, deposition_rate,
                                     debris, terrain)

    # Each band's terrain row and its provenance summary, attached once so every task of the band shares them.
    if terrain !== nothing
        terrain isa TerrainShading || throw(ArgumentError("terrain must be a TerrainShading, got $(typeof(terrain))"))
        bands = map(bands) do b
            k = terrain_band_index(terrain, b.lo)
            merge(b, (; terrain_sky_view = terrain.sky_view[k],
                      terrain_beam_mean = sum(terrain.beam[:, :, k] .* sind.(terrain.sun_elevation)) /
                                          sum(sind.(terrain.sun_elevation) .* ones(1, length(terrain.sun_azimuth)))))
        end
    end

    # Each band's observation on the full record, before a restart trims it: a band keeps its own
    # series however `_runnable_bands` and `_bands_after` reshape the list.
    if albedo_observation !== nothing
        bands = map(bands) do b
            times = collect(lookup(b.forcing, Ti))
            obs = band_albedo_observation(albedo_observation.record, b, times;
                                          longitude = albedo_observation.longitude,
                                          latitude = albedo_observation.latitude,
                                          albedo_observation.rule...)
            merge(b, (; albedo_observed_white_sky = DimArray(obs.values, (Ti(times),)),
                      albedo_observation_source = obs.source, albedo_observation_donor_lo = obs.donor_lo,
                      albedo_observation_n_pixels = obs.n_pixels, albedo_observation_n_days = obs.n_days,
                      albedo_observation_n_days_climatology = obs.n_days_climatology))
        end
    end

    # Resuming: keep only forcing newer than the saved state, and let each run inherit its saved column
    # instead of spinning up again. The saved time is the last *output* time, and every forcing step up to
    # and including it has already been consumed.
    #
    # A continuation is expected to have fetched only the new steps, so the spinup window will usually not
    # be present in this forcing at all. That is fine while every run has a saved profile, and
    # `_spinup_climatology` throws `SpinupWindowUnavailable` naming the window if one does not — which is
    # the honest outcome, since the alternative is spinning one band up on a different climate than the
    # rest of the file and saying nothing.
    if restart !== nothing
        _validate_tile_restart(restart, bands, delta_temperatures, precipitation_scalings)
        # Checked before the timestep subset, so a parameter change is reported as such rather than
        # masked by a `ForcingUpToDate` from a record that was never extended.
        _validate_restart_parameters(restart, parameters; force_restart, what = "tile")
        bands = _bands_after(bands, restart.time)
        albedo_observation === nothing || (bands = [merge(b, (; albedo_observed_white_sky =
            b.albedo_observed_white_sky[Ti(Where(t -> t > restart.time))])) for b in bands])
        n_new = length(dims(first(bands).forcing, Ti))
        n_new >= MIN_FORCING_STEPS || throw(ForcingUpToDate(restart.time, n_new))
        @info "Resuming tile from saved profiles" restart_time=restart.time new_steps=n_new bands=n_band
    end

    # The span of forcing this run integrates: from its first step to one step past its last, which is
    # what every cumulative series in the output accumulates over (see `record_years`).
    run_time = lookup(first(bands).forcing, Ti)
    forcing_start = first(run_time)
    forcing_step = Dates.value(Millisecond(run_time[2] - run_time[1])) / 1000

    profiles = Array{Union{Nothing,DimStack}}(nothing, n_band, n_dt, n_ps)

    # One flat task list rather than nested threaded loops: bands per tile range from a handful to
    # ~60 while perturbations are a fixed few, so threading either loop alone would leave threads
    # idle on the tiles whose loop is shorter than the thread count.
    tasks = vec([(i_band, i_dt, i_ps) for i_ps in 1:n_ps, i_dt in 1:n_dt, i_band in 1:n_band])
    results = Vector{Union{Nothing,NamedTuple}}(nothing, length(tasks))

    run_one = function (t)
        i_band, i_dt, i_ps = tasks[t]
        band = bands[i_band]
        delta = delta_temperatures[i_dt]
        pscale = precipitation_scalings[i_ps]

        # No elevation or glacier adjustment: the band forcing is already at the band center and
        # already decoupled. Rebuilt per task rather than shared across perturbations, so concurrent
        # tasks never hand each other the same object. The impurity metadata is the run's own, which
        # `gemb` requires the forcing's impurity layers to equal.
        # The observation is attached after the perturbation: NaN marks a step without one, which the
        # adjustments' finite-value validation would refuse.
        perturbed = _perturbed_forcing(band.forcing, delta, pscale; hold_precipitation_phase)
        terrain === nothing ||
            (perturbed = apply_terrain_shading(perturbed, terrain, band.lo;
                                               latitude = (tile.bounds.lat_min + tile.bounds.lat_max) / 2,
                                               longitude = (tile.bounds.lon_min + tile.bounds.lon_max) / 2))
        albedo_observation === nothing ||
            (perturbed = _with_layer(perturbed, :albedo_observed_white_sky,
                                     parent(band.albedo_observed_white_sky)))
        cf = initialize_forcing(_with_impurity_metadata(perturbed, mp))

        # The band's own bare-ice albedo, carried on the band by `resolve_downscaling`. Built per
        # task, so concurrent tasks never share it, and used for the spinup as well as the run: a
        # column spun up at one ice albedo and then run at another starts from a state the run's own
        # physics would not have produced.
        mp_band = _with_albedo_ice(mp, band.albedo_ice)
        hasproperty(band, :dry_deposition_rate) && (mp_band = ConstructionBase.setproperties(mp_band,
            (; impurity_dry_deposition_rate = band.dry_deposition_rate)))

        # A saved column is the point of a restart: it carries the spun-up state forward, so the spinup
        # is skipped rather than repeated over a window this forcing may not even contain.
        profile = restart === nothing ? nothing :
                  get(restart.profiles, (i_band, i_dt, i_ps), nothing)

        if profile === nothing
            restart === nothing ||
                @warn "No saved profile for this run; spinning up over the tile's spinup window" band=band.center delta pscale window
            cf_spinup = _spinup_climatology(cf, window, mp_band)
            # The depth is fixed by the initial profile, so the firn-air tolerance can only be converted
            # into the density one `gemb_spinup` tests once that profile exists.
            initial = spinup_seed === nothing ? nothing : spinup_seed(i_band)
            initial === nothing && (initial = initialize_profile(mp_band, cf_spinup))
            # The FAC trend is the *only* convergence criterion. `convergence_delta_density` is passed
            # explicitly as `nothing` rather than left out, so that the single-criterion design is visible
            # here and not mistaken for an omission: a step between consecutive cycles both passes a column
            # that is still drifting and fails a settled one whose jitter exceeds it.
            profile = gemb_spinup(initial, cf_spinup, mp_band; simulation_years_maximum, drift_window,
                                  convergence_delta_density = nothing,
                                  convergence_drift_density = _spinup_drift_tolerance(
                                      initial, cf_spinup, mp_band, convergence_drift_fac),
                                  _base_tolerance_kw(base_temperature_tolerance)...)
        end
        output = gemb(profile, cf, mp_band)
        # Debris insulates only where the clean column loses its snow each year. Where its spin-up
        # surface mass balance is positive the band is accumulation area, debris there is buried in
        # firn and carried into the ice, and the band runs as clean ice.
        debris_active = hasproperty(band, :debris_fraction) && band.debris_fraction > 0 &&
                        !_accumulation_area(profile)
        debris_series = debris_active ?
                        _debris_column_series(band, cf, mp_band, window; simulation_years_maximum) :
                        nothing

        if length(dims(output, Ti)) == 0
            @warn "GEMB produced no output for this run; dropping band" band=band.center delta pscale
            return nothing
        end

        on_output === nothing || on_output(output; band, delta, pscale)

        # Extracted here so `output` goes out of scope with the task. Held for every task at once it
        # would be n_band*n_dt*n_ps profile stacks of (Z x Ti), which for a 60-band tile over decades
        # is far more than the machine has.
        # Referenced to the column this run started from, so `dh` and its terms share one epoch and
        # `dh == dh_mass + dh_water + dh_firn + dh_residual` at every output time.
        components = height_change_components(output; initial_profile = profile)
        series = Dict{Symbol,Vector{Float64}}()
        for v in TILE_MASS_VARIABLES
            series[v] = haskey(output, v) ? Vector{Float64}(output[v]) :
                        zeros(Float64, length(dims(output, Ti)))
        end
        series[:dh] = components.total
        series[:dh_mass] = components.mass
        series[:dh_water] = components.water
        series[:dh_firn] = components.firn
        series[:dh_residual] = components.residual
        series[:firn_air_content] = Vector{Float64}(output[:firn_air_content])
        for v in TILE_DIAGNOSTIC_VARIABLES
            # Required rather than defaulted to zero: a zero would report that the branch never
            # fired when the GEMB in use does not count it.
            haskey(output, v) ||
                throw(ErrorException("GEMB output has no `$(v)` layer; this GEMB does not count " *
                                     "the wet cells its thermal solve freezes"))
            series[v] = Vector{Float64}(output[v])
        end
        if debris_series !== nothing
            debris_series.time == collect(dims(output, Ti)) || throw(ErrorException(
                "the debris column of band $(band.center) m has a different output time axis"))
            f = band.debris_fraction
            for (v, values) in series
                values .= (1 - f) .* values .+ f .* debris_series.series[v]
            end
        end

        provenance = _stack_provenance(output)
        hasproperty(band, :debris_fraction) &&
            (provenance["debris_fraction_applied"] = debris_active ? band.debris_fraction : 0.0)
        return (; i_band, i_dt, i_ps,
                time = collect(dims(output, Ti)),
                series,
                base_at_ice_density = column_reaches_ice_density(output),
                profile = gemb_profile(output),
                provenance)
    end

    # Dynamic scheduling: task costs differ by orders of magnitude between bands, and a static split
    # can leave one thread holding the longest.
    if threaded && Threads.nthreads() > 1 && length(tasks) > 1
        Threads.@threads :dynamic for t in eachindex(tasks)
            results[t] = run_one(t)
        end
    else
        for t in eachindex(tasks)
            results[t] = run_one(t)
        end
    end

    # Serial reduction in task order, so the totals do not depend on completion order and the threaded
    # run reproduces the serial one exactly. Floating-point addition is not associative, so an
    # accumulate-as-they-land reduction would not.
    out_time = DateTime[]
    bands_series = Dict{Symbol,Array{Float64,4}}()
    provenance = Dict{String,Any}()
    run_provenance = Dict{String,Array{Float64,3}}()
    shallow_base = Int[]

    for res in results
        res === nothing && continue
        if isempty(out_time)
            out_time = res.time
            for v in (TILE_MASS_VARIABLES..., TILE_HEIGHT_VARIABLES..., TILE_DIAGNOSTIC_VARIABLES...)
                bands_series[v] = zeros(length(out_time), n_band, n_dt, n_ps)
            end
        elseif res.time != out_time
            throw(ErrorException(
                "output time axis differs between bands of the same tile (band " *
                "$(bands[res.i_band].center) m); cannot aggregate"))
        end
        _collect_run_provenance!(run_provenance, provenance, res, parameters, (n_band, n_dt, n_ps))
        res.base_at_ice_density || push!(shallow_base, res.i_band)
        for (v, values) in res.series
            @views bands_series[v][:, res.i_band, res.i_dt, res.i_ps] .= values
        end
        profiles[res.i_band, res.i_dt, res.i_ps] = res.profile
    end

    isempty(out_time) && throw(ErrorException("no band of this tile produced any output"))

    # The datum for a height series is a column whose base is already ice. Where it is not, the series
    # under-counts compaction — silently and progressively — so the bands it happened on are named
    # rather than left to be inferred from a drifting residual.
    isempty(shallow_base) ||
        @warn("Some bands ended with their deepest cell below ice density, so their height change " *
              "under-counts compaction; deepen the column with `column_depth_max`",
              bands = [bands[i].center for i in unique(shallow_base)])

    band_areas = [Float64(b.area) for b in bands]
    totals = _tile_totals(bands_series, band_areas)

    band_provenance = [_band_provenance(band) for band in bands]
    merge!(provenance, applied.settings)
    # Where the resolved parameters came from, as against what they were: `applied.provenance` names the
    # albedo product, the fit behind it and the parameter file, none of which a continuation has to
    # match. Merged here and not into `parameters` for exactly that reason.
    merge!(provenance, applied.provenance)
    provenance["n_bands"] = n_band
    provenance["time_coverage_start"] = forcing_start
    provenance["forcing_time_step_seconds"] = forcing_step
    provenance["mie2cubickm"] = mie2cubickm(band_areas)
    provenance["max_dh_residual"] = maximum(abs, bands_series[:dh_residual])
    merge!(provenance, _refreeze_thermal_summary(bands_series[:refreeze_thermal_count],
                                                 bands_series[:refreeze_thermal],
                                                 bands_series[:refreeze], band_areas))
    # How much of this tile's forcing was borrowed from a neighbouring cell, because the cell holding
    # the ice falls outside the reanalysis land mask, and from how far away the furthest loan came.
    # `unrecovered` is ice no cell could supply forcing for at all: it is *not* in `glacier_area_km2`,
    # so a total computed from this tile understates its hypsometry by that much.
    provenance["n_cells_substituted"] = sum(Int(b.n_cells_substituted) for b in bands)
    provenance["substituted_area_km2"] = sum(Float64(b.area_substituted) for b in bands)
    provenance["max_donor_distance_km"] = maximum(Float64(b.max_donor_distance_km) for b in bands)
    # Ice this tile holds but did not model, by cause, so the gap between the tile's totals and its
    # hypsometry is a recorded number rather than something a reader has to notice. All zero on a tile
    # whose every band was runnable, which is the common case.
    merge!(provenance, accounting.provenance)
    provenance["lost_area_fraction_maximum"] = Float64(lost_area_fraction_maximum)
    provenance["band_validation_delta_temperatures"] = validation_deltas
    provenance["band_validation_precipitation_scalings"] = validation_scalings
    # One tile-level convergence verdict, and the only spinup outcome reduced to a scalar: a tile is
    # settled when every one of its columns is, so this is `all` and not a sample. The per-run detail is
    # in `run_provenance["spinup_converged"]`, which is where a reader finds *which* column failed. A
    # `NaN` slot is a run that produced no output rather than one that failed to settle — those are
    # counted by `n_bands_dropped` — so it does not make the tile unconverged.
    #
    # An unconverged spinup is kept, not refused: its column still carries a firn-air trend into the
    # transient, so how much ice that affects is recorded — the number of columns, and the glacier
    # area of the bands with any such column — and reported once for the tile.
    if haskey(run_provenance, "spinup_converged")
        flags = run_provenance["spinup_converged"]
        provenance["spinup_converged"] = all(f -> isnan(f) || f == 1.0, flags)
        unsettled = flags .== 0.0
        unsettled_bands = [any(view(unsettled, i, :, :)) for i in axes(unsettled, 1)]
        provenance["spinup_n_unconverged"] = count(unsettled)
        provenance["spinup_unconverged_area_km2"] = sum(band_areas[unsettled_bands]; init = 0.0)
        any(unsettled) && @warn("Spinup did not converge for some columns of this tile; they enter " *
                                "the transient with a residual firn-air trend",
                                tile = tile.name, n_unconverged = count(unsettled),
                                n_columns = count(!isnan, flags),
                                bands = [bands[i].center for i in findall(unsettled_bands)],
                                unconverged_area_km2 = round(provenance["spinup_unconverged_area_km2"];
                                                             digits = 2),
                                simulation_years_maximum)
    end

    return GlacierTileRun(
        tile.index, tile.name, geotile_id(tile.bounds), tile.bounds,
        nrow(tile.core), length(applied.bands),
        [(; b.lo, b.hi, b.center, area = Float64(b.area), n_cells = Int(b.n_cells)) for b in bands],
        delta_temperatures, precipitation_scalings, out_time,
        bands_series, totals, profiles, band_provenance, run_provenance, parameters, provenance,
    )
end

"""
    record_years(run::GlacierTileRun) -> Float64

The span, in years of 365.25 days, that the cumulative series of `run` accumulate over: from the
first forcing step to the end of the last one, `last(run.time) + step - time_coverage_start`. Each
output time stamps the last forcing step of its interval, so this covers every interval including the
first. A record-mean rate is `run.totals[name][end, i_dt, i_ps] / record_years(run)`.
"""
function record_years(run::GlacierTileRun)
    start = run.provenance["time_coverage_start"]
    step = Millisecond(round(Int, 1000 * run.provenance["forcing_time_step_seconds"]))
    return _decimal_years(last(run.time) + step - start)
end

# Sort one run's `spinup_*`/`climatology_*` provenance into the per-run arrays and the tile-level
# constants.
#
# Three cases, in this order. A key that is a *setting* — listed in `parameters`, and so compared by
# `tile_run_disposition` — is already a global and is left alone; `gemb` echoes several of those back on
# its output, so they arrive here mixed in with the outcomes. What remains and is numeric is a per-run
# outcome: every column spins up independently, so it gets a slot at its own `(band, delta_temperature,
# precipitation_scaling)`. What remains and is not numeric describes the climatology the whole tile was
# built on, so it stays a scalar — and disagreeing across runs would mean flattening something that is
# genuinely per-run, which throws rather than keeping whichever value landed last.
function _collect_run_provenance!(run_provenance, provenance, res, parameters, dims::NTuple{3,Int})
    for (key, value) in res.provenance
        haskey(parameters, key) && continue
        # `Bool <: Real`, so this covers the convergence flags; `nothing` is not `Real` and falls through
        # to the scalar branch, where the writer omits it as it does today.
        if value isa Real
            slots = get!(() -> fill(NaN, dims), run_provenance, key)
            slots[res.i_band, res.i_dt, res.i_ps] = Float64(value)
            # A key some runs report as a number and others as `nothing` belongs to the per-run array
            # alone, or it would also stand as a scalar with one run's value.
            delete!(provenance, key)
        elseif haskey(run_provenance, key)
            continue                      # numeric for some other run; the array owns it
        elseif haskey(provenance, key)
            provenance[key] == value || throw(ErrorException(
                "provenance key $key differs between runs of the same tile ($(provenance[key]) vs " *
                "$value) but is not numeric, so it cannot be stored per run; make it numeric or " *
                "stop varying it"))
        else
            provenance[key] = value
        end
    end
    return nothing
end

# A band's forcing at one perturbation point: the temperature offset, then the precipitation scaling.
# The one definition the band validation and the run share, so a band validated is the band run.
_perturbed_forcing(forcing, delta, pscale; hold_precipitation_phase::Bool = false) =
    precipitation_adjust(temperature_adjust(forcing, delta; hold_precipitation_phase), pscale)

# Which bands can be perturbed into forcing GEMB will accept, and which cannot.
#
# The high bands of a tile are lapse extrapolations well above every contributing reanalysis surface —
# on Khumbu a quarter of the glacier area is, and the top bands by ~2.6 km. Extrapolated that far the
# forcing can leave the range `climate_forcing`'s validator allows: at 8750 m a -1 K perturbation drops
# the re-derived downward longwave to 48.8 W/m² against a floor of 50. That is the validator doing its
# job, not a bug, and it is checked here rather than left to fail inside a task — where it would take
# the whole tile down with it and lose the 98% of the area that is perfectly runnable.
#
# A band is kept only if **every** requested perturbation works. Keeping it for some and not others
# would leave the perturbation grid covering different areas at different corners, so a `dv` at
# -1 K would not be comparable to one at 0 K — and comparing those corners is the entire purpose of
# the grid.
#
# Only the adjustment chain is run here, not a spinup, so this costs a pass over each band's record per
# perturbation against thousands of column-years of simulation.
function _runnable_bands(bands, delta_temperatures, precipitation_scalings;
                         hold_precipitation_phase::Bool = false)
    keep = similar(bands, 0)
    dropped = NamedTuple[]

    for band in bands
        failure = nothing
        for pscale in precipitation_scalings, delta in delta_temperatures
            try
                initialize_forcing(_perturbed_forcing(band.forcing, delta, pscale;
                                                      hold_precipitation_phase))
            catch e
                e isa InterruptException && rethrow()
                is_caller_error(e) && rethrow()
                failure = (; delta, pscale, message = sprint(showerror, e))
                break
            end
        end
        if failure === nothing
            push!(keep, band)
        else
            push!(dropped, (; band.lo, band.hi, band.center, band.area, band.area_unrecovered,
                            failure...))
        end
    end

    if !isempty(dropped)
        area = sum(d.area for d in dropped)
        total = sum(b.area for b in bands)
        @warn("Elevation bands dropped: their forcing could not be perturbed into the range " *
              "`climate_forcing` validates. Expected at the top of a heavily extrapolated tile; the " *
              "tile's totals cover the remaining area only.",
              n_dropped = length(dropped),
              centers = [d.center for d in dropped],
              dropped_area_km2 = round(area, digits = 2),
              dropped_area_fraction = round(area / total, digits = 4),
              first_reason = first(dropped).message)
    end
    return keep, dropped
end

# The ice of `tile.core` in each interval of `applied.bands`, in km², summed over cells in table order
# as `elevation_interval_forcing` sums a band's area and its unrecovered area.
function _tile_interval_areas(tile, applied)
    area = zeros(length(applied.bands))
    for row in eachrow(tile.core)
        area .+= _interval_areas(row, applied.bands)
    end
    return area
end

# A band or interval is identified by its edges, the identity `elevation_interval_forcing` gives it;
# `modelled_intervals` may give them as `(lo, hi)` tuples.
_interval_key(b) = (Float64(b.lo), Float64(b.hi))
_interval_key(edges::Tuple{Real,Real}) = (Float64(edges[1]), Float64(edges[2]))

# The intervals holding ice that lie outside `modelled_intervals`, each `(; lo, hi, center, area)`
# with the interval's whole ice, and the bands that remain. Everything is modelled when
# `modelled_intervals` is `nothing`.
function _exclude_unmodelled(applied, interval_area, bands, modelled_intervals)
    modelled_intervals === nothing && return NamedTuple[], bands
    allowed = Set(_interval_key(iv) for iv in modelled_intervals)
    known = Set(_interval_key(iv) for iv in applied.bands)
    unknown = setdiff(allowed, known)
    isempty(unknown) || throw(ArgumentError(
        "modelled_intervals holds interval(s) $(sort!(collect(unknown))) that are not elevation " *
        "intervals of this downscaling, so the two describe different hypsometries"))
    excluded = [_interval_drop(applied.bands[i], interval_area[i])
                for i in eachindex(applied.bands, interval_area)
                if interval_area[i] > 0 && !(_interval_key(applied.bands[i]) in allowed)]
    return excluded, filter(b -> _interval_key(b) in allowed, bands)
end

# The elevation intervals of `applied.bands` holding ice that `bands` has no band for, each
# `(; lo, hi, center, area)` with the interval's whole ice in km². Intervals outside
# `modelled_intervals` are counted by `_exclude_unmodelled` instead.
function _intervals_without_bands(applied, interval_area, bands, modelled_intervals)
    present = Set(_interval_key(b) for b in bands)
    allowed = modelled_intervals === nothing ? nothing :
              Set(_interval_key(iv) for iv in modelled_intervals)
    return [_interval_drop(applied.bands[i], interval_area[i])
            for i in eachindex(applied.bands, interval_area)
            if interval_area[i] > 0 && !(_interval_key(applied.bands[i]) in present) &&
               (allowed === nothing || _interval_key(applied.bands[i]) in allowed)]
end

_interval_drop(iv, area) = (; lo = iv.lo, hi = iv.hi, center = Float64(iv.center), area)

# Where the tile's ice went: modelled in a kept band, dropped with a whole interval, or unrecovered
# inside a kept band. A band that failed validation is dropped with the ice no cell could supply
# forcing for, since that ice is in the same interval. Returns the totals and the provenance keys.
function _lost_area_accounting(bands, excluded, interval_drops, validation_drops, tile_ice_area)
    modelled = sum(Float64(b.area) for b in bands; init = 0.0)
    unrecovered = sum(Float64(b.area_unrecovered) for b in bands; init = 0.0)
    validation = [(; d.lo, d.hi, d.center, area = Float64(d.area) + Float64(d.area_unrecovered))
                  for d in validation_drops]
    by_cause = ((:without_forcing, interval_drops), (:failed_validation, validation),
                (:not_modelled, excluded))
    drops = sort!([(; center = Float64(d.center), area = Float64(d.area),
                    cause = dropped_band_cause_code(cause))
                   for (cause, list) in by_cause for d in list]; by = d -> d.center)
    area_of(list) = sum(Float64(d.area) for d in list; init = 0.0)
    dropped = area_of(drops)
    provenance = Dict{String,Any}(
        "glacier_area_km2" => modelled,
        "hypsometry_area_km2" => tile_ice_area,
        "unrecovered_area_km2" => unrecovered,
        "n_bands_dropped" => length(drops),
        "dropped_area_km2" => dropped,
        "n_intervals_without_forcing" => length(interval_drops),
        "intervals_without_forcing_area_km2" => area_of(interval_drops),
        "n_bands_failed_validation" => length(validation),
        "validation_dropped_area_km2" => area_of(validation),
        "n_bands_excluded" => length(excluded),
        "excluded_area_km2" => area_of(excluded),
        "lost_area_km2" => dropped + unrecovered)
    # NetCDF holds no empty attribute, so the list is written only when there is something in it; an
    # absent list reads back as no drops.
    if !isempty(drops)
        provenance["dropped_band_centers"] = [d.center for d in drops]
        provenance["dropped_band_areas"] = [d.area for d in drops]
        provenance["dropped_band_causes"] = [Float64(d.cause) for d in drops]
        provenance["dropped_band_cause_meanings"] = join(string.(DROPPED_BAND_CAUSES), " ")
    end
    return (; modelled, unrecovered, dropped, lost_area_km2 = dropped + unrecovered,
            interval_drops, validation, excluded, provenance)
end

function _lost_area_message(tile, a, fraction_maximum)
    r(x) = round(x; digits = 2)
    total = a.provenance["hypsometry_area_km2"]
    parts = String[]
    for (label, list) in (("no band forcing", a.interval_drops),
                          ("failed perturbation validation", a.validation),
                          ("not modelled by the reference run", a.excluded))
        isempty(list) || push!(parts, "$label: $(r(sum(d.area for d in list))) km² at " *
                                      "$(join([d.center for d in list], ", ")) m")
    end
    a.unrecovered > 0 && push!(parts, "unrecovered inside modelled bands: $(r(a.unrecovered)) km²")
    return "tile $(tile.name) would leave $(r(a.lost_area_km2)) km² of its $(r(total)) km² of ice " *
           "unmodelled ($(r(100 * a.lost_area_km2 / total)) %), above the " *
           "$(100 * fraction_maximum) % allowed by `lost_area_fraction_maximum`: " *
           join(parts, "; ") * ". `elevation_interval_forcing` and the band validation log why " *
           "each interval was dropped."
end

# Per-tile totals from the per-band series: volume from the height change, mass from the fluxes.
#
# The two are not interchangeable. `dh` carries the firn compaction term, so `dh * density_ice` is not
# the mass change; and mass alone cannot produce a height, since a column can lose air without losing
# mass. Keeping the conversions in one place is what stops a caller reaching for the wrong one.
"""
    _refreeze_thermal_summary(count, mass, refreeze, band_areas) -> Dict{String,Any}

The tile-level summary of GEMB's thermal-solve freezing (`TILE_DIAGNOSTIC_VARIABLES`), from per-band
interval series shaped `(time, band, delta_temperature, precipitation_scaling)`:

- `refreeze_thermal_cell_steps`: the cell-steps, over every band, run and output interval, at which the
  solve froze a wet cell's water itself (the sum of `count`).
- `refreeze_thermal_area_km2`: the glacier area of the bands where that happened in any run.
- `max_refreeze_thermal` [kg m-2]: the largest record total of `mass` in any one (band, run).
- `refreeze_thermal_fraction`: the area-weighted share of `refreeze` that the solve froze, over all
  bands, runs and intervals; 0 when nothing refroze.
"""
function _refreeze_thermal_summary(count::AbstractArray{<:Real,4}, mass::AbstractArray{<:Real,4},
                                   refreeze::AbstractArray{<:Real,4}, band_areas::AbstractVector)
    axes(count) == axes(mass) == axes(refreeze) ||
        throw(DimensionMismatch("count, mass and refreeze must share axes: $(axes(count)), " *
                                "$(axes(mass)), $(axes(refreeze))"))
    axes(count, 2) == axes(band_areas, 1) ||
        throw(DimensionMismatch("band axis $(axes(count, 2)) does not match band_areas " *
                                "$(axes(band_areas, 1))"))
    fired = [any(>(0), view(count, :, i, :, :)) for i in axes(count, 2)]
    weight = reshape(band_areas, 1, :, 1, 1)
    refrozen_total = sum(refreeze .* weight)
    return Dict{String,Any}(
        "refreeze_thermal_cell_steps" => round(Int, sum(count)),
        "refreeze_thermal_area_km2" => sum(band_areas[i] for i in axes(count, 2) if fired[i];
                                           init = 0.0),
        "max_refreeze_thermal" => Float64(maximum(sum(mass; dims = 1); init = 0.0)),
        "refreeze_thermal_fraction" => refrozen_total > 0 ?
                                       Float64(sum(mass .* weight) / refrozen_total) : 0.0)
end

function _tile_totals(bands_series, band_areas)
    totals = Dict{Symbol,Array{Float64,3}}()
    n_t, _, n_dt, n_ps = size(bands_series[:dh])

    # Volume-type totals (km³ of ice equivalent) from the metre-valued series. Already cumulative for
    # the three `dh` terms; `fac` is the exception and is deliberately not accumulated — it is the
    # column's absolute firn air volume, a state rather than a flux, so a running sum of it would mean
    # nothing.
    for (name, source) in ((:dv, :dh), (:dv_mass, :dh_mass), (:dv_firn, :dh_firn),
                           (:fac, :firn_air_content))
        out = zeros(n_t, n_dt, n_ps)
        for i_ps in 1:n_ps, i_dt in 1:n_dt
            @views out[:, i_dt, i_ps] .=
                tile_volume_change(bands_series[source][:, :, i_dt, i_ps], band_areas)
        end
        totals[name] = out
    end

    # Mass-type totals (Gt) from the kg m-2 fluxes, plus the column budget assembled from them. The
    # budget uses the same formula `gemb_glacier_cell` records in `CELL_MASS_CHANGE_FORMULA`, with
    # `blowing_snow` added because a tile run carries it: `rain` is a fraction of `precipitation` and
    # must not be added again, and `refreeze` moves no mass across the column boundary.
    #
    # **Accumulated along time**, unlike the per-band series they are weighted from. GEMB reports a
    # mass flux as an interval sum, so the per-band series holds one output period's worth; the volume
    # totals beside these are cumulative by construction (`dh` is `-cumsum(ice_flux)`), and a `totals`
    # dict mixing the two would invite exactly the comparison that cannot be made — a record-long
    # volume change against a single month's melt. Cumulative is also the form the altimetry `dv`/`dm`
    # these are compared against take.
    for v in TILE_MASS_VARIABLES
        out = zeros(n_t, n_dt, n_ps)
        for i_ps in 1:n_ps, i_dt in 1:n_dt
            @views out[:, i_dt, i_ps] .=
                cumsum(tile_mass_total(bands_series[v][:, :, i_dt, i_ps], band_areas))
        end
        totals[v] = out
    end
    totals[:dm] = totals[:precipitation] .- totals[:runoff] .+
                  totals[:evaporation_condensation] .+ totals[:blowing_snow]

    return totals
end

# `gemb_spinup`'s `base_temperature_tolerance` [K] when one is given, else nothing, so GEMB's default stands.
# `Inf` keeps the zero-flux base adapting every cycle but drops it as an exit criterion.
_base_tolerance_kw(tol) = tol === nothing ? (;) : (; base_temperature_tolerance = Float64(tol))

# Whether the spun-up clean column `profile` is accumulation area: a positive surface mass balance
# over its final spin-up cycle (GEMB's `spinup_smb_rate` provenance). Every `gemb_spinup` profile
# carries it, so its absence is an error rather than a default.
function _accumulation_area(profile)
    r = get(_stack_provenance(profile), "spinup_smb_rate", nothing)
    (r isa Real && isfinite(r)) || error("the spun-up profile has no finite spinup_smb_rate (got $(repr(r))), " *
                                         "so its band cannot be classed as accumulation or ablation area")
    return r > 0
end

# The model parameters of the debris column of `band`: `mp_band`, which carries the band's snow
# physics, with GEMB's debris lower boundary at the band's debris thickness and albedo, the snow-free
# surface on that albedo and the debris emissivity and roughness, and the ice at depth at 273.15 K or
# the band's mean air temperature, whichever is lower.
function _debris_model_parameters(band, mp_band::ModelParameters, cf)
    return ConstructionBase.setproperties(mp_band,
        (; lower_boundary = :debris, debris_thickness = band.debris_thickness,
           ground_albedo = band.debris_albedo, ground_emissivity = DEBRIS_EMISSIVITY,
           ground_roughness = DEBRIS_ROUGHNESS,
           ground_temperature_deep = min(GEMB.CtoK, cf.temperature_air_mean)))
end

# Surface emissivity and aerodynamic roughness [m] of supraglacial debris: the medians of the
# debris-property compilation of Groeneveld et al. (2025, Earth Syst. Sci. Data 17), as the debris
# energy-balance models of the debris-cover intercomparison use them.
const DEBRIS_EMISSIVITY = 0.94
const DEBRIS_ROUGHNESS = 0.016

"""
    _debris_column_series(band, cf, mp_band, window; simulation_years_maximum)
        -> (; time, series)

The series a tile run keeps for one band (the keys of `run_one`'s `series`), from the debris column
of `band` under the forcing `cf`, spun up on the same climatology window as the clean column.

The column holds no firn and its debris and resolved ice keep their thickness, so its height change
is the snow-depth change less the cumulative replacing ice (`-cumsum(ice_flux)`), its mass term the
surface mass balance over the glacier (`precipitation + evaporation_condensation −
evaporation_condensation_ground + blowing_snow − runoff`) over `density_ice`, its water term minus
the change in liquid held in the snow, its firn term the change in the snow's air relative to ice,
and its residual what those leave of the height change. `refreeze_thermal` and its count are zero:
GEMB's ground path does not count them separately.
"""
function _debris_column_series(band, cf, mp_band::ModelParameters, window;
                               simulation_years_maximum)
    mp_d = _debris_model_parameters(band, mp_band, cf)
    cf_spinup = _spinup_climatology(cf, window, mp_d)
    profile = gemb_spinup(initialize_profile(mp_d, cf_spinup), cf_spinup, mp_d;
                          simulation_years_maximum)
    output = gemb(profile, cf, mp_d)
    n = length(dims(output, Ti))
    layer(v) = haskey(output, v) ? Vector{Float64}(output[v]) : zeros(Float64, n)
    series = Dict{Symbol,Vector{Float64}}()
    for v in TILE_MASS_VARIABLES
        series[v] = layer(v)
    end
    ρi = mp_d.density_ice
    snow_state(p, i) = begin
        mat = view(parent(p[:material]), :, i); dz = view(parent(p[:dz]), :, i)
        ρ = view(parent(p[:density]), :, i); w = view(parent(p[:water]), :, i)
        s = mat .== GEMB.MATERIAL_SNOW
        (sum(dz[s]; init = 0.0), sum(w[s]; init = 0.0),
         sum(dz[s] .* (ρi .- min.(ρ[s], ρi)); init = 0.0) / ρi)
    end
    depth0, water0, air0 = snow_state(profile, 1)
    st = [snow_state(output, i) for i in 1:n]
    depth = first.(st); water = getindex.(st, 2); air = last.(st)
    smb = layer(:precipitation) .+ layer(:evaporation_condensation) .-
          layer(:evaporation_condensation_ground) .+ layer(:blowing_snow) .- layer(:runoff)
    total = (depth .- depth0) .- cumsum(layer(:ice_flux))
    mass = cumsum(smb) ./ ρi
    liquid = -(water .- water0) ./ ρi
    firn = air .- air0
    series[:dh] = total
    series[:dh_mass] = mass
    series[:dh_water] = liquid
    series[:dh_firn] = firn
    series[:dh_residual] = total .- mass .- liquid .- firn
    series[:firn_air_content] = firn .+ air0
    for v in TILE_DIAGNOSTIC_VARIABLES
        series[v] = zeros(Float64, n)
    end
    return (; time = collect(dims(output, Ti)), series)
end

# What a band's forcing recorded about the parameters applied to it, as the attributes a reader needs to
# judge it without re-deriving. The keys are the band forcing's own, so the writer and the aggregation
# cannot drift about their names.
function _band_provenance(band)
    meta = DimensionalData.metadata(band.forcing)
    keep = ("extrapolation_above_reanalysis", "temperature_lapse_rate",
            "glacier_decoupling_factor_mean", "glacier_decoupling_factor_n_fit_held",
            "glacier_decoupling_factor_n_fit_in_domain", "n_timesteps_above_freezing",
            "n_grid_cells_substituted", "substituted_area", "max_donor_distance_km",
            "unrecovered_area")
    prov = Dict{String,Any}(k => meta[k] for k in keep if haskey(meta, k))
    # The bare-ice albedo this band ran at, on the band itself — as the lapse rate and the decoupling
    # factor already are. The band dimension of the output is this list, reshaped by `_runnable_bands`
    # and `_bands_after`, so a value carried here cannot fall out of step with the band it describes.
    # The source is its `BARE_ICE_ALBEDO_SOURCES` index, because these become numeric variables.
    prov["bare_ice_albedo"] = Float64(band.albedo_ice)
    prov["bare_ice_albedo_source"] = Float64(bare_ice_albedo_source_code(band.albedo_ice_source))
    hasproperty(band, :dry_deposition_rate) && (prov["dry_deposition_rate"] = band.dry_deposition_rate)
    if hasproperty(band, :terrain_sky_view)
        prov["terrain_sky_view"] = band.terrain_sky_view
        prov["terrain_beam_mean"] = band.terrain_beam_mean
    end
    if hasproperty(band, :debris_fraction)
        prov["debris_fraction"] = band.debris_fraction
        prov["debris_thickness"] = band.debris_thickness
        prov["debris_albedo"] = band.debris_albedo
    end
    if hasproperty(band, :albedo_observation_source)
        prov["albedo_observation_source"] = Float64(findfirst(==(band.albedo_observation_source),
                                                              BAND_ALBEDO_SOURCES) - 1)
        prov["albedo_observation_donor_lower"] = band.albedo_observation_donor_lo
        prov["albedo_observation_n_pixels"] = Float64(band.albedo_observation_n_pixels)
        prov["albedo_observation_n_days"] = Float64(band.albedo_observation_n_days)
        prov["albedo_observation_n_days_climatology"] = Float64(band.albedo_observation_n_days_climatology)
    end
    for source in DOWNSCALING_SOURCES
        for key in ("glacier_decoupling_factor_n_$source",
                    "glacier_decoupling_factor_n_$(source)_above_freezing",
                    "temperature_lapse_rate_n_$source")
            haskey(meta, key) && (prov[key] = meta[key])
        end
    end
    return prov
end

"""
    tile_run_parameters(mp::ModelParameters, applied; spinup_window) -> Dict{String,Any}

The settings that define *how* a tile was run, as netCDF global attributes.

These are exactly the values that must be identical for a continuation to be a continuation rather than
a different experiment spliced onto an old record, so they are what a restart is checked against. Every
`ModelParameters` field is included, prefixed `model_`, except those in `GEMB.DERIVED_PARAMETERS` —
the fields `gemb` computes from the forcing and overwrites whatever it is handed. The package versions
and source trees ([`software_provenance`](@ref)) are included too.

The downscaling settings from `applied` are included for the same reason: two runs of one tile that
resolved their lapse rate differently are different experiments, and a file that recorded only the
model parameters could not tell them apart.

`background_black_carbon`, as [`gemb_glacier_tile`](@ref) takes it, replaces `mp.black_carbon_snow`
before the parameters are recorded and adds `background_black_carbon_*` keys: the largest region and
every region's share, the basis and optics, the proxy region, the measured BC, dust and non-BC
loadings, the reference albedo reduction and its grain radius and zenith angle (converted loadings
only), and the source. Without it no such key is written. `effective_black_carbon` does the same
for an effective loading ([`effective_black_carbon`](@ref)), with `effective_black_carbon_*` keys; at
most one of the two may be given.

`physics_member`, a [`physics_member`](@ref), adds the `physics_*` keys that name it, after checking
that `mp`, `applied` and the loading are the configuration it names.

`precipitation_phase` and `hold_precipitation_phase` (see [`gemb_glacier_tile`](@ref), whose defaults
they share) are recorded as `physics_precipitation_phase` and `physics_precipitation_phase_held`.
`station_correction` and `albedo_observation` (see [`gemb_glacier_tile`](@ref)) add
`forcing_station_correction`, `forcing_wind_correction` and the `albedo_observation*` keys.
"""
function tile_run_parameters(mp::ModelParameters, applied::AppliedDownscaling; spinup_window,
                             simulation_years_maximum = nothing, convergence_drift_fac = nothing,
                             drift_window = nothing, base_temperature_tolerance = nothing,
                             donor_max_distance_km = nothing,
                             climatology_method = nothing, climatology_n_years = nothing,
                             background_black_carbon = nothing, effective_black_carbon = nothing,
                             physics_member = nothing, precipitation_phase::Symbol = :jennings2018,
                             hold_precipitation_phase::Bool = precipitation_phase === :jennings2018,
                             station_correction = nothing, albedo_observation = nothing,
                             deposition_rate = nothing, debris = nothing, terrain = nothing)
    mp = _with_snow_loading(mp, background_black_carbon, effective_black_carbon)
    physics_member === nothing || _assert_physics_member(physics_member, mp, applied,
                                                         background_black_carbon,
                                                         effective_black_carbon)
    params = Dict{String,Any}("spinup_window_start" => string(spinup_window[1]),
                              "spinup_window_stop" => string(spinup_window[2]))
    # How the columns were settled. Two runs that spun up to different tolerances, or under different
    # ceilings, are different experiments — and with a hard ceiling "converged" and "ran out of cycles"
    # are the same outcome unless the ceiling is on record.
    simulation_years_maximum === nothing ||
        (params["spinup_simulation_years_maximum"] = Float64(simulation_years_maximum))
    convergence_drift_fac === nothing ||
        (params["spinup_convergence_drift_fac"] = Float64(convergence_drift_fac))
    drift_window === nothing || (params["spinup_drift_window"] = drift_window)
    base_temperature_tolerance === nothing ||
        (params["spinup_base_temperature_tolerance"] = Float64(base_temperature_tolerance))
    # How the cycle was built from that window. `:average` and `:representative` produce columns
    # equilibrated to different climates — averaging removes most of the melt — so this is a setting and
    # not provenance, and a run that changes it must not compare as current against one that did not.
    climatology_method === nothing ||
        (params["spinup_climatology_method"] = string(climatology_method))
    climatology_n_years === nothing ||
        (params["spinup_climatology_n_years"] = Int(climatology_n_years))
    # How far a masked cell was allowed to borrow forcing (see `elevation_interval_forcing`). Two runs
    # under different caps rest on different forcing for the same cells, so they are not the same
    # experiment even though every model parameter matches.
    donor_max_distance_km === nothing ||
        (params["forcing_donor_max_distance_km"] = Float64(donor_max_distance_km))
    merge!(params, applied.settings)
    merge!(params, software_provenance())
    # Only when a background loading was applied, so a tile written without one still compares as
    # current; the loading itself is `model_black_carbon_snow` below either way.
    background_black_carbon === nothing ||
        _record_background_black_carbon!(params, background_black_carbon)
    effective_black_carbon === nothing ||
        _record_effective_black_carbon!(params, effective_black_carbon)
    physics_member === nothing || merge!(params, physics_member_parameters(physics_member))
    params["physics_precipitation_phase"] = string(precipitation_phase)
    params["physics_precipitation_phase_held"] = hold_precipitation_phase
    # Recorded only when given, so a tile written without them still compares as current.
    if station_correction !== nothing
        params["forcing_station_correction"] = string(something(station_correction.group, "none"))
        params["forcing_wind_correction"] = string(something(station_correction.wind_group, "none"))
    end
    albedo_observation === nothing || merge!(params, _albedo_observation_parameters(albedo_observation))
    deposition_rate === nothing || (params["impurity_dry_deposition"] = "per_band")
    debris === nothing || (params["debris"] = "per_band")
    terrain === nothing || (params["terrain_shading"] = "per_band";
                            params["terrain_resolution_m"] = terrain.resolution_m;
                            params["terrain_horizon_distance_m"] = terrain.horizon_distance_m)
    for field in propertynames(mp)
        field in GEMB.DERIVED_PARAMETERS && continue
        params["model_" * string(field)] = getproperty(mp, field)
    end
    # The bare-ice albedo each band was actually run at, which `model_albedo_ice` cannot express —
    # that field is now only the fallback for a band the observations did not resolve. Recorded as
    # the whole vector so re-deriving the albedo product invalidates a restart, as it must: the same
    # forcing under a different `albedo_ice` per band is a different experiment.
    #
    # Only when the resolution actually had a profile. Without one every band runs at `mp.albedo_ice`
    # exactly as before, and a tile written then must still compare as current.
    if get(applied.settings, "downscaling_bare_ice_albedo_available", false) === true
        _record_bare_ice_albedo!(params, [(b.albedo_ice, b.albedo_ice_source)
                                          for b in applied.bands])
    end
    return params
end

# `mp` at the snow impurity loading a tile runs under: the background or the effective loading when
# one is given, `mp.black_carbon_snow` otherwise.
function _with_snow_loading(mp, background_black_carbon, effective_black_carbon)
    background_black_carbon === nothing || effective_black_carbon === nothing || throw(ArgumentError(
        "give a background loading or an effective loading, not both"))
    loading = background_black_carbon === nothing ? effective_black_carbon : background_black_carbon
    return loading === nothing ? mp : _with_black_carbon_snow(mp, loading.black_carbon_snow)
end

"""
    tile_station_correction(cells) -> NamedTuple

The station correction of a tile's glacier forcing, for the `station_correction` keyword of
[`gemb_glacier_tile`](@ref): `(; group, wind_group)` of [`era5land_station_correction`](@ref) for
the RGI 7.0 o1 region holding most of the tile's glacier area ([`tile_rgi_o1_region`](@ref)),
glaciers and ice caps rather than ice sheets: no longwave offset and the `:arctic_ice_cap` wind
factor in Arctic Canada, the Greenland periphery, Svalbard and the Russian Arctic, and `:alpine`
for both elsewhere.
"""
function tile_station_correction(cells)
    region = tile_rgi_o1_region(cells)
    arctic = region in _UNCORRECTED_RGI_REGIONS
    return (; group = arctic ? nothing : :alpine, wind_group = arctic ? :arctic_ice_cap : :alpine)
end
