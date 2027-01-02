# Terrain shading of glacier elevation bands.

@testset "terrain shading: flat ground is unshaded" begin
    Z = fill(1000.0, 60, 60)
    g = falses(60, 60); g[20:40, 20:40] .= true
    ts = terrain_shading(Z, g; dx = 90.0, dy = 90.0, band_edges = 900:100:1200, horizon_distance_m = 3000.0)
    @test ts.band_lo == [1000]
    @test ts.n_cells == [21 * 21]
    @test ts.sky_view[1] ≈ 1.0
    @test all(isapprox.(ts.beam[:, :, 1], 1.0; atol = 1e-12))
end

@testset "terrain shading: a wall to the south shades a northern cell at low sun" begin
    # Rows run north to south (ysign = -1): j = 1 is the north edge. A 1000 m wall along the southern rows.
    nx, ny = 40, 80
    Z = fill(0.0, nx, ny); Z[:, 60:80] .= 1000.0
    g = falses(nx, ny); g[18:22, 50] .= true                  # 10 cells (900 m) north of the wall's face
    ts = terrain_shading(Z, g; dx = 90.0, dy = 90.0, band_edges = [-50, 50], horizon_distance_m = 5000.0)
    # The wall subtends atan(1000 / 900) ≈ 48° to the south: a southern sun below it is blocked, above it is not.
    south = findfirst(a -> abs(a - 175) < 1e-9, ts.sun_azimuth)
    north = findfirst(a -> abs(a - 5) < 1e-9, ts.sun_azimuth)
    low = findfirst(e -> e == 30.0, ts.sun_elevation)
    high = findfirst(e -> e == 66.0, ts.sun_elevation)
    @test ts.beam[low, south, 1] == 0.0
    @test ts.beam[high, south, 1] ≈ 1.0
    @test ts.beam[low, north, 1] ≈ 1.0
    @test 0.5 < ts.sky_view[1] < 1.0
end

@testset "terrain shading: a sloping cell faces the sun" begin
    # A plane rising to the north at 20°: a cell facing south sees more beam from a southern sun than flat ground.
    nx, ny = 30, 30
    s = tand(20) * 90.0
    Z = [s * (ny - j) for i in 1:nx, j in 1:ny]              # j = 1 north, higher
    g = falses(nx, ny); g[13:17, 15] .= true
    ts = terrain_shading(Z, g; dx = 90.0, dy = 90.0, band_edges = [-10_000, 10_000], horizon_distance_m = 500.0)
    south = findfirst(a -> abs(a - 175) < 1e-9, ts.sun_azimuth)
    e30 = findfirst(e -> e == 30.0, ts.sun_elevation)
    # cos i / sin e for a south-facing 20° slope and a sun at 30° elevation, 5° off due south.
    want = (sind(20) * cosd(30) * cosd(5) + cosd(20) * sind(30)) / sind(30)
    @test ts.beam[e30, south, 1] ≈ want rtol = 1e-3
end

@testset "terrain shading: forcing adjustment" begin
    t = collect(DateTime(2001, 6, 21):Hour(1):DateTime(2001, 6, 22, 23))
    n = length(t)
    f = DimStack((; shortwave_downward = DimArray(fill(400.0, n), (Ti(t),)),
                  shortwave_downward_diffuse = DimArray(fill(100.0, n), (Ti(t),)),
                  longwave_downward = DimArray(fill(250.0, n), (Ti(t),)),
                  temperature_air = DimArray(fill(263.15, n), (Ti(t),))))
    unit = TerrainShading([1000], [1], [1.0], collect(2.0:4.0:90.0), collect(5.0:10.0:355.0),
                          ones(23, 36, 1), 90.0, 25_000.0)
    g = apply_terrain_shading(f, unit, 1000; latitude = 35.0, longitude = 76.0)
    # A unit factor leaves SW unchanged where the sun is up and the longwave unchanged at sky view 1.
    up = [GEMB_GlacierSims._sun_position(35.0, 76.0, x, Hour(1))[2] > 0 for x in t]
    @test parent(g[:shortwave_downward])[up] ≈ fill(400.0, count(up))
    @test parent(g[:longwave_downward]) ≈ fill(250.0, n)
    # Zero beam, sky view 0.8: SW is the diffuse part times 0.8; LW mixes toward σT⁴.
    dark = TerrainShading([1000], [1], [0.8], unit.sun_elevation, unit.sun_azimuth, zeros(23, 36, 1), 90.0, 25_000.0)
    h = apply_terrain_shading(f, dark, 1000; latitude = 35.0, longitude = 76.0)
    @test all(isapprox.(parent(h[:shortwave_downward]), 80.0))
    @test all(isapprox.(parent(h[:shortwave_downward_diffuse]), 80.0))
    @test parent(h[:longwave_downward]) ≈ fill(0.8 * 250 + 0.2 * 5.670374419e-8 * 263.15^4, n)
    # The nearest band stands in for a band without factors of its own.
    @test terrain_band_index(dark, 1300) == 1
end

@testset "terrain shading: NetCDF round trip and a tile run" begin
    ts = TerrainShading([1000, 1100], [4, 9], [0.9, 0.7], collect(2.0:4.0:90.0), collect(5.0:10.0:355.0),
                        rand(23, 36, 2), 90.0, 25_000.0)
    path = joinpath(mktempdir(), "terrain.nc")
    write_terrain_shading(path, Dict("N46_E010" => ts))
    back = read_terrain_shading(path, "N46_E010.nc")
    @test back.band_lo == ts.band_lo && back.n_cells == ts.n_cells && back.sky_view ≈ ts.sky_view
    @test back.beam ≈ Float32.(ts.beam)
    @test read_terrain_shading(path, "N00_E000") === nothing
    # A shaded tile run melts less than the unshaded one and records the factors.
    dark = TerrainShading([1000, 1300], [1, 1], [0.6, 0.6], ts.sun_elevation, ts.sun_azimuth, fill(0.5, 23, 36, 2),
                          90.0, 25_000.0)
    free = _tiny_tile_run([0.5, 0.5])
    shaded = _tiny_tile_run([0.5, 0.5]; terrain = dark)
    @test sum(shaded.bands_series[:melt]) < sum(free.bands_series[:melt])
    @test shaded.band_provenance[1]["terrain_sky_view"] == 0.6
    @test shaded.parameters["terrain_shading"] == "per_band"
    @test !haskey(free.parameters, "terrain_shading")
end
