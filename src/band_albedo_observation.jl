"""
Daily MODIS albedo of a tile's elevation bands, turned into the white-sky albedo observation GEMB
assimilates (`albedo_observed_white_sky`).

The record ([`read_band_albedo_record`](@ref)) holds, per 2° tile and 100 m band of glacier elevation,
the daily median MCD43A3 white-sky shortwave albedo of the band's 500 m pixels that are at least 95 %
glacier in RGI 7.0. [`band_albedo_observation`](@ref) places a band's value at the forcing step
nearest local solar noon, the time MCD43A3 albedo is reported at, under the rule the GEMB v2.0 paper
validated at on-ice weather stations and firn cores:

- a value of at least `snow_albedo` (0.65) is snow, and is kept only on clear days, when the band's
  daily SW↓ over the top-of-atmosphere irradiance is at least `clear_transmissivity` (0.6): a cloudy
  day's MCD43A3 value is a fit to the clear views of its 16-day window, not that day's surface;
- a darker value is exposed ice or firn, and is kept on every day;
- a value outside (0.05, 0.95) is dropped, as in the firn-core runs of the GEMB v2.0 paper:
  MCD43A3 albedo can exceed 1, which GEMB does not accept as an observation;
- outside the record (the spinup, the years before it and any after it) each band takes its own
  day-of-year climatology: the median of its values that pass the valid range within
  `climatology_half_window` days of that calendar day over every year of the record, under the same
  clear-day rule. Every year then sees the same observation statistics, so the model state carries no
  step where the record starts or ends. A calendar day the record never observes (the northern-hemisphere
  sample cache holds late April to mid October only) carries no observation in any year.

A band the record does not observe borrows the nearest observed band of the same tile within
`borrow_distance` (200 m); the borrowing is recorded with the band.
"""

"""
    BAND_ALBEDO_SOURCES

How a band's albedo observation was resolved: `:none` (no observed band within the borrowing
distance; the band runs free), `:observed` (the band's own pixels) and `:borrowed` (the nearest
observed band of the tile). Recorded as the 0-based index `band_albedo_observation_source`.
"""
const BAND_ALBEDO_SOURCES = (:none, :observed, :borrowed)

# The open range of a record value that is used as an observation.
const BAND_ALBEDO_VALID_RANGE = (0.05, 0.95)

"""
    BAND_ALBEDO_OBSERVATION_DEFAULTS

The default rule of [`band_albedo_observation`](@ref): `snow_albedo = 0.65`,
`clear_transmissivity = 0.6`, `borrow_distance = 200.0` m, `climatology_outside_record = true` and
`climatology_half_window = 7.0` days.
"""
const BAND_ALBEDO_OBSERVATION_DEFAULTS = (; snow_albedo = 0.65, clear_transmissivity = 0.6,
                                          borrow_distance = 200.0, climatology_outside_record = true,
                                          climatology_half_window = 7.0)

# Fewest record values a calendar day's climatology needs before it is used.
const BAND_ALBEDO_CLIMATOLOGY_MIN_VALUES = 3

"""
    read_band_albedo_record(path, tile_name) -> NamedTuple

The record's bands for one tile: `(; path, history, day0, band_lo, n_pixels, albedo)`, where
`band_lo[i]` is the lower edge [m] of band `i`, `n_pixels[i]` its pixel count and `albedo[:, i]` its
daily albedo from `day0` (NaN where unobserved). A tile the record holds no pixel of has no bands.
`tile_name` is as [`tile_output_name`](@ref) gives it, with or without the `.nc` extension.
"""
function read_band_albedo_record(path::AbstractString, tile_name::AbstractString)
    name = replace(basename(tile_name), r"\.nc$" => "")
    NCDatasets.NCDataset(path) do ds
        tiles = ds["tile"][:]
        cols = findall(==(name), tiles)
        # The day axis is CF time ("days since 2000-01-01"), which NCDatasets decodes to DateTime.
        day0 = Date(first(ds["day"][:]))
        history = string(get(ds.attrib, "history", ""))
        isempty(cols) && return (; path = String(path), history, day0, band_lo = Int[],
                                 n_pixels = Int[], albedo = Matrix{Float32}(undef, ds.dim["day"], 0))
        band_lo = Int.(ds["band_lo"][cols])
        n_pixels = Int.(ds["n_pixels"][cols])
        a = ds["albedo"]
        # One contiguous read where the tile's units are contiguous, as the record writes them.
        albedo = cols == first(cols):last(cols) ? Array{Float32}(a.var[:, first(cols):last(cols)]) :
                 reduce(hcat, (Array{Float32}(a.var[:, c]) for c in cols))
        order = sortperm(band_lo)
        return (; path = String(path), history, day0, band_lo = band_lo[order],
                n_pixels = n_pixels[order], albedo = albedo[:, order])
    end
end

"""
    band_albedo_observation(record, band, times; longitude, latitude, kwargs...) -> NamedTuple

The white-sky albedo observation of `band` on the forcing steps `times`, from a tile's `record`
([`read_band_albedo_record`](@ref)), as `(; values, source, donor_lo, n_pixels, n_days)`:

- `values`: one value per step, NaN except at the step nearest local solar noon of a day with a
  value that passes the rule (see the module notes), taken from the band's day-of-year climatology on a
  day outside the record when `climatology_outside_record`;
- `source`: one of [`BAND_ALBEDO_SOURCES`](@ref);
- `donor_lo`: the lower edge [m] of the band whose pixels were used (the band's own when observed,
  NaN when none);
- `n_pixels`: that band's pixel count; `n_days`: the number of steps carrying a value, of which
  `n_days_climatology` come from the climatology.

`band` needs `lo` (its lower edge [m]) and `forcing`, whose `shortwave_downward` [W m-2] gives the
daily transmissivity against the top-of-atmosphere irradiance at (`longitude`, `latitude`) [degrees].

# Keywords
- `snow_albedo`, `clear_transmissivity`, `borrow_distance`, `climatology_outside_record`,
  `climatology_half_window`: see [`BAND_ALBEDO_OBSERVATION_DEFAULTS`](@ref).
"""
function band_albedo_observation(record, band, times::AbstractVector{DateTime}; longitude::Real,
                                 latitude::Real,
                                 snow_albedo::Real = BAND_ALBEDO_OBSERVATION_DEFAULTS.snow_albedo,
                                 clear_transmissivity::Real =
                                     BAND_ALBEDO_OBSERVATION_DEFAULTS.clear_transmissivity,
                                 borrow_distance::Real = BAND_ALBEDO_OBSERVATION_DEFAULTS.borrow_distance,
                                 climatology_outside_record::Bool =
                                     BAND_ALBEDO_OBSERVATION_DEFAULTS.climatology_outside_record,
                                 climatology_half_window::Real =
                                     BAND_ALBEDO_OBSERVATION_DEFAULTS.climatology_half_window)
    n = length(times)
    none = (; values = fill(NaN, n), source = :none, donor_lo = NaN, n_pixels = 0, n_days = 0,
            n_days_climatology = 0)
    observed = [any(isfinite, view(record.albedo, :, i)) for i in eachindex(record.band_lo)]
    any(observed) || return none
    d = [observed[i] ? abs(record.band_lo[i] - band.lo) : typemax(Int) for i in eachindex(record.band_lo)]
    i = argmin(d)
    d[i] <= borrow_distance || return none
    source = d[i] == 0 ? :observed : :borrowed
    noon = solar_noon_steps(times, longitude)
    τ = daily_transmissivity(band.forcing[:shortwave_downward], times; longitude, latitude)
    values = fill(NaN, n)
    column = view(record.albedo, :, i)
    climatology = climatology_outside_record ?
                  band_albedo_climatology(column, record.day0; half_window = climatology_half_window) : nothing
    n_clim = 0
    for (date, k) in noon
        j = Dates.value(date - record.day0) + 1
        inside = checkbounds(Bool, column, j)
        a = inside ? Float64(column[j]) :
            climatology === nothing ? NaN : climatology[_calendar_day(date)]
        (isfinite(a) && BAND_ALBEDO_VALID_RANGE[1] < a < BAND_ALBEDO_VALID_RANGE[2]) || continue
        a >= snow_albedo && !(get(τ, date, NaN) >= clear_transmissivity) && continue
        values[k] = a
        inside || (n_clim += 1)
    end
    return (; values, source, donor_lo = Float64(record.band_lo[i]), n_pixels = record.n_pixels[i],
            n_days = count(isfinite, values), n_days_climatology = n_clim)
end

# The day of a leap year with the month and day of `date`, 1-366: the same calendar day in every year.
_calendar_day(date::Date) = dayofyear(Date(2000, month(date), day(date)))

"""
    band_albedo_climatology(column, day0; half_window = 7.0) -> Vector{Float64}

The day-of-year climatology of one band's daily record `column` (day 1 = `day0`): for each calendar day
1-366 ([`_calendar_day`](@ref)), the median of the record values inside the valid range
(`BAND_ALBEDO_VALID_RANGE`) on calendar days within `half_window` days of it, in every year of the
record. NaN for a calendar day with fewer than `BAND_ALBEDO_CLIMATOLOGY_MIN_VALUES` such values.
"""
function band_albedo_climatology(column::AbstractVector, day0::Date; half_window::Real = 7.0)
    half_window >= 0 || throw(ArgumentError("half_window must be at least 0, got $half_window"))
    by_day = [Float64[] for _ in 1:366]
    for j in eachindex(column)
        a = Float64(column[j])
        (isfinite(a) && BAND_ALBEDO_VALID_RANGE[1] < a < BAND_ALBEDO_VALID_RANGE[2]) || continue
        push!(by_day[_calendar_day(day0 + Day(j - firstindex(column)))], a)
    end
    w = floor(Int, half_window)
    clim = fill(NaN, 366)
    for c in 1:366
        pool = reduce(vcat, (by_day[mod1(c + o, 366)] for o in -w:w))
        length(pool) >= BAND_ALBEDO_CLIMATOLOGY_MIN_VALUES && (clim[c] = median(pool))
    end
    return clim
end

"""
    solar_noon_steps(times, longitude) -> Vector{Pair{Date,Int}}

For each local solar date covered by `times`, the index of the step nearest local solar noon at
`longitude` [degrees east], with local solar time taken as UTC + longitude/15 h. A date whose nearest
step is more than one forcing step from noon (a partial day at either end of `times`) is left out.
"""
function solar_noon_steps(times::AbstractVector{DateTime}, longitude::Real)
    length(times) >= 2 || throw(ArgumentError("solar noon steps need at least two forcing steps"))
    offset = Millisecond(round(Int, Float64(longitude) / 15 * 3_600_000))
    step = Dates.value(Millisecond(times[2] - times[1]))
    best = Dict{Date,Tuple{Int,Int}}()
    for k in eachindex(times)
        t = times[k] + offset
        dt = abs(Dates.value(t - (DateTime(Date(t)) + Hour(12))))
        date = Date(t)
        (haskey(best, date) && best[date][2] <= dt) || (best[date] = (k, dt))
    end
    return sort!([date => kd[1] for (date, kd) in best if kd[2] <= step]; by = first)
end

"""
    daily_transmissivity(shortwave_downward, times; longitude, latitude) -> Dict{Date,Float64}

Each local solar date's summed `shortwave_downward` over its summed top-of-atmosphere irradiance at
(`longitude`, `latitude`) (GEMB_ClimateForcing `solar_geometry`). NaN for a date without sun.
"""
function daily_transmissivity(shortwave_downward, times::AbstractVector{DateTime}; longitude::Real,
                              latitude::Real)
    length(times) >= 2 || throw(ArgumentError("a transmissivity needs at least two forcing steps"))
    step = times[2] - times[1]
    toa = GEMB_ClimateForcing.solar_geometry(latitude, longitude, times; step).shortwave_toa
    sw = parent(shortwave_downward)
    offset = Millisecond(round(Int, Float64(longitude) / 15 * 3_600_000))
    num = Dict{Date,Float64}(); den = Dict{Date,Float64}()
    for k in eachindex(times)
        date = Date(times[k] + offset)
        num[date] = get(num, date, 0.0) + sw[k]
        den[date] = get(den, date, 0.0) + toa[k]
    end
    return Dict(date => (den[date] > 0 ? num[date] / den[date] : NaN) for date in keys(num))
end

# The run parameters that identify an albedo observation: a tile run with a different record, rule or
# borrowing distance is a different experiment.
function _albedo_observation_parameters(observation)
    p = Dict{String,Any}("albedo_observation" => "modis_white_sky_band_daily",
                         "albedo_observation_record" => basename(observation.record.path),
                         "albedo_observation_record_history" => observation.record.history)
    for (k, v) in pairs(observation.rule)
        p["albedo_observation_" * string(k)] = Float64(v)
    end
    return p
end

"""
    band_albedo_assimilation(record; longitude, latitude, kwargs...) -> NamedTuple

The `albedo_observation` keyword of [`gemb_glacier_tile`](@ref): a tile's `record`
([`read_band_albedo_record`](@ref)), the point the daily transmissivity is taken at (the tile centre)
and the rule of [`band_albedo_observation`](@ref) (`snow_albedo`, `clear_transmissivity`,
`borrow_distance`).
"""
function band_albedo_assimilation(record; longitude::Real, latitude::Real, kwargs...)
    rule = merge(BAND_ALBEDO_OBSERVATION_DEFAULTS, NamedTuple(kwargs))
    keys(rule) == keys(BAND_ALBEDO_OBSERVATION_DEFAULTS) || throw(ArgumentError(
        "unknown albedo observation settings $(setdiff(keys(rule), keys(BAND_ALBEDO_OBSERVATION_DEFAULTS)))"))
    return (; record, longitude = Float64(longitude), latitude = Float64(latitude), rule)
end
