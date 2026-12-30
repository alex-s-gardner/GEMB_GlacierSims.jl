# The per-band MODIS albedo observation and its assimilation in tile runs. Uses `_tiny_band_forcing` and
# `_tiny_tile_run` from `test_pipeline_audit.jl`.

# A record of one tile with bands at `band_lo`, daily albedo from 2000-01-01 given per band as a function
# of the day index, written to a NetCDF file shaped as `modis_band_daily.jl` writes it.
function _band_record_file(band_lo, albedo_of; tile = "N46_E010", days = 3 * 366)
    path = joinpath(mktempdir(), "record.nc")
    NCDatasets.NCDataset(path, "c") do ds
        NCDatasets.defDim(ds, "day", days); NCDatasets.defDim(ds, "unit", length(band_lo) + 1)
        ds.attrib["history"] = "test record"
        v = NCDatasets.defVar(ds, "day", Int32, ("day",);
                              attrib = ["units" => "days since 2000-01-01", "calendar" => "proleptic_gregorian"])
        v.var[:] = 0:(days - 1)
        NCDatasets.defVar(ds, "tile", String, ("unit",))[:] = [fill(tile, length(band_lo)); "S10_W078"]
        NCDatasets.defVar(ds, "band_lo", Int32, ("unit",))[:] = [band_lo; 4000]
        NCDatasets.defVar(ds, "n_pixels", Int32, ("unit",))[:] = [fill(7, length(band_lo)); 1]
        a = Float32[j <= length(band_lo) ? albedo_of(j, d) : 0.5 for d in 1:days, j in 1:(length(band_lo) + 1)]
        NCDatasets.defVar(ds, "albedo", Float32, ("day", "unit"); fillvalue = NaN32)[:, :] = a
    end
    return path
end

@testset "band albedo observation: noon steps and transmissivity" begin
    t = collect(DateTime(2000, 6, 1):Hour(1):DateTime(2000, 6, 3, 23))
    # At 0° the nearest step to local noon is 12 UTC; at 90° E local time is 6 h ahead, so 06 UTC.
    @test [k for (_, k) in solar_noon_steps(t, 0.0)] == [13, 37, 61]
    # The local date that starts at 18 UTC on 3 June has no step near its noon, so it is left out.
    noon90 = solar_noon_steps(t, 90.0)
    @test first.(noon90) == Date(2000, 6, 1):Day(1):Date(2000, 6, 3)
    @test all(hour(t[k]) == 6 for (_, k) in noon90)
    # A forcing at exactly the top-of-atmosphere irradiance has a transmissivity of 1; half of it, 0.5.
    toa = GEMB_ClimateForcing.solar_geometry(46.0, 10.0, t; step = Hour(1)).shortwave_toa
    τ = daily_transmissivity(toa, t; longitude = 10.0, latitude = 46.0)
    @test all(v -> v ≈ 1.0, (τ[d] for d in Date(2000, 6, 1):Day(1):Date(2000, 6, 3)))
    τh = daily_transmissivity(toa ./ 2, t; longitude = 10.0, latitude = 46.0)
    @test τh[Date(2000, 6, 2)] ≈ 0.5
    @test_throws "at least two forcing steps" daily_transmissivity(toa[1:1], t[1:1]; longitude = 0.0, latitude = 0.0)
end

@testset "band albedo observation: clear-day rule and borrowing" begin
    # Band 1000 m: snow (0.8) on even days, ice (0.4) on odd days. Band 1300 m: unobserved.
    path = _band_record_file([1000, 1300], (j, d) -> j == 2 ? NaN : (iseven(d) ? 0.8 : 0.4))
    rec = read_band_albedo_record(path, "N46_E010.nc")
    @test rec.band_lo == [1000, 1300] && rec.n_pixels == [7, 7] && rec.day0 == Date(2000)
    @test isempty(read_band_albedo_record(path, "N00_E000").band_lo)
    t = collect(DateTime(2000, 1, 1):Hour(1):DateTime(2000, 1, 10, 23))
    toa = GEMB_ClimateForcing.solar_geometry(46.0, 10.0, t; step = Hour(1)).shortwave_toa
    stack(sw) = DimStack((; shortwave_downward = DimArray(sw, (Ti(t),))))
    clear = (; lo = 1000, forcing = stack(0.8 .* toa))
    cloudy = (; lo = 1000, forcing = stack(0.3 .* toa))
    kw = (; longitude = 10.0, latitude = 46.0)
    o = band_albedo_observation(rec, clear, t; kw...)
    noon = [k for (_, k) in solar_noon_steps(t, 10.0)]
    @test o.source === :observed && o.donor_lo == 1000 && o.n_days == 10
    @test count(isfinite, o.values) == 10 && all(isfinite, o.values[noon])
    @test o.values[noon] ≈ [iseven(d) ? 0.8 : 0.4 for d in 1:10] atol = 1e-6
    # Under cloud the snow days are dropped and the ice days kept.
    o = band_albedo_observation(rec, cloudy, t; kw...)
    @test o.n_days == 5 && all(v -> v ≈ 0.4, filter(isfinite, o.values))
    # A band 100 m away borrows; one 300 m away does not; a wider distance lets it.
    @test band_albedo_observation(rec, (; lo = 1100, forcing = clear.forcing), t; kw...).source === :borrowed
    far = (; lo = 1300, forcing = clear.forcing)
    @test band_albedo_observation(rec, far, t; kw...).source === :none
    @test all(isnan, band_albedo_observation(rec, far, t; kw...).values)
    @test band_albedo_observation(rec, far, t; kw..., borrow_distance = 300).source === :borrowed
    # Days before the record carry nothing when the climatology is off.
    early = collect(DateTime(1999, 12, 20):Hour(1):DateTime(1999, 12, 31, 23))
    early_band = (; lo = 1000, forcing = DimStack((; shortwave_downward =
        DimArray(fill(500.0, length(early)), (Ti(early),)))))
    @test band_albedo_observation(rec, early_band, early; kw..., climatology_outside_record = false).n_days == 0
    @test_throws "unknown albedo observation settings" band_albedo_assimilation(rec; kw..., snow = 0.7)
    # Retrievals above 0.95 (MCD43A3 can exceed 1) are not observations.
    bright = read_band_albedo_record(_band_record_file([1000], (j, d) -> 1.02), "N46_E010")
    @test band_albedo_observation(bright, clear, t; kw...).n_days == 0
end

@testset "band albedo observation: climatology outside the record" begin
    # A record of 2000-2002 whose band is 0.3 in June-August and 0.8 otherwise.
    path = _band_record_file([1000], (j, d) -> month(Date(2000) + Day(d - 1)) in 6:8 ? 0.3 : 0.8)
    rec = read_band_albedo_record(path, "N46_E010")
    clim = band_albedo_climatology(view(rec.albedo, :, 1), rec.day0)
    @test length(clim) == 366
    @test clim[dayofyear(Date(2000, 7, 15))] ≈ 0.3 atol = 1e-6
    @test clim[dayofyear(Date(2000, 1, 15))] ≈ 0.8 atol = 1e-6
    # A day before the record takes the climatology of its calendar day, under the same clear-day rule:
    # an ice value on any day, a snow value only on a clear day.
    kw = (; longitude = 10.0, latitude = 46.0)
    for (t0, want) in ((DateTime(1990, 7, 10), 0.3), (DateTime(1990, 1, 10), 0.8))
        t = collect(t0:Hour(1):(t0 + Day(5) - Hour(1)))
        toa = GEMB_ClimateForcing.solar_geometry(46.0, 10.0, t; step = Hour(1)).shortwave_toa
        clear = (; lo = 1000, forcing = DimStack((; shortwave_downward = DimArray(0.8 .* toa, (Ti(t),)))))
        o = band_albedo_observation(rec, clear, t; kw...)
        @test o.n_days == 5 && o.n_days_climatology == 5
        @test all(v -> isapprox(v, want; atol = 1e-6), filter(isfinite, o.values))
        cloudy = (; lo = 1000, forcing = DimStack((; shortwave_downward = DimArray(0.3 .* toa, (Ti(t),)))))
        @test band_albedo_observation(rec, cloudy, t; kw...).n_days == (want < 0.65 ? 5 : 0)
    end
    # Inside the record nothing comes from the climatology.
    t = collect(DateTime(2001, 7, 1):Hour(1):DateTime(2001, 7, 3, 23))
    toa = GEMB_ClimateForcing.solar_geometry(46.0, 10.0, t; step = Hour(1)).shortwave_toa
    o = band_albedo_observation(rec, (; lo = 1000, forcing = DimStack((; shortwave_downward =
        DimArray(0.8 .* toa, (Ti(t),))))), t; kw...)
    @test o.n_days == 3 && o.n_days_climatology == 0
    # A calendar day the record never observes has no climatology.
    gap = read_band_albedo_record(_band_record_file([1000], (j, d) -> month(Date(2000) + Day(d - 1)) == 1 ? NaN : 0.4), "N46_E010")
    @test isnan(band_albedo_climatology(view(gap.albedo, :, 1), gap.day0)[dayofyear(Date(2000, 1, 15))])
    @test_throws "half_window must be at least 0" band_albedo_climatology(view(gap.albedo, :, 1), gap.day0; half_window = -1)
end

@testset "band albedo observation: a tile run assimilates it" begin
    # Two bands on the melting forcing of `_tiny_tile_run` (2000-2002): the lower observed at 0.2 every
    # day, the upper 300 m away and so free. The observed band is darkened, so it melts more, and the
    # free band is the run without an observation bit for bit.
    path = _band_record_file([1000], (j, d) -> 0.2)
    rec = read_band_albedo_record(path, "N46_E010")
    obs = band_albedo_assimilation(rec; longitude = 11.0, latitude = 47.0, borrow_distance = 50.0)
    free = _tiny_tile_run([0.5, 0.5])
    run = _tiny_tile_run([0.5, 0.5]; albedo_observation = obs)
    @test sum(run.bands_series[:melt][:, 1, 1, 1]) > 1.05 * sum(free.bands_series[:melt][:, 1, 1, 1])
    @test run.bands_series[:melt][:, 2, 1, 1] == free.bands_series[:melt][:, 2, 1, 1]
    @test run.band_provenance[1]["albedo_observation_source"] == 1.0
    @test run.band_provenance[2]["albedo_observation_source"] == 0.0
    @test run.band_provenance[1]["albedo_observation_n_days"] > 1000
    @test run.parameters["albedo_observation"] == "modis_white_sky_band_daily"
    @test run.parameters["albedo_observation_borrow_distance"] == 50.0
    @test !haskey(free.parameters, "albedo_observation")
end

@testset "tile station correction" begin
    alps = _cp_table([(lon = 10.0, lat = 46.0, z = 3000.0, glm = 1.0, bins = [(3050, 1.0)])])
    svalbard = _cp_table([(lon = 16.0, lat = 78.5, z = 500.0, glm = 1.0, bins = [(550, 1.0)])])
    @test tile_station_correction(alps) == (; group = :alpine, wind_group = :alpine)
    @test tile_station_correction(svalbard) == (; group = nothing, wind_group = :arctic_ice_cap)
    p = tile_run_parameters(initialize_parameters(), _flat_applied(collect(DateTime(2000):Hour(1):DateTime(2000, 1, 2)), [(1000, 1100)]);
                            spinup_window = (DateTime(2000), DateTime(2000, 12, 31, 23)),
                            station_correction = tile_station_correction(svalbard))
    @test p["forcing_station_correction"] == "none" && p["forcing_wind_correction"] == "arctic_ice_cap"
end
