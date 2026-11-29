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
    # Days before the record carry nothing.
    early = collect(DateTime(1999, 12, 20):Hour(1):DateTime(1999, 12, 31, 23))
    @test band_albedo_observation(rec, (; lo = 1000, forcing = DimStack((; shortwave_downward =
        DimArray(fill(500.0, length(early)), (Ti(early),))))), early; kw...).n_days == 0
    @test_throws "unknown albedo observation settings" band_albedo_assimilation(rec; kw..., snow = 0.7)
    # Retrievals above 0.95 (MCD43A3 can exceed 1) are not observations.
    bright = read_band_albedo_record(_band_record_file([1000], (j, d) -> 1.02), "N46_E010")
    @test band_albedo_observation(bright, clear, t; kw...).n_days == 0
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
