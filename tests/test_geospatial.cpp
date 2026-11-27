#include "roadguard/geospatial/gps_telemetry.hpp"
#include <cassert>
#include <iostream>
#include <cmath>
#include <sstream>
#include <filesystem>

namespace fs = std::filesystem;
using namespace roadguard::geospatial;

static fs::path find_workspace_root() {
    fs::path curr = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(curr / "problem.txt") && fs::exists(curr / "data")) {
            return curr;
        }
        if (!curr.has_parent_path() || curr == curr.parent_path()) break;
        curr = curr.parent_path();
    }
    return fs::current_path();
}

static std::string resolve_test_path(const std::string& rel_path) {
    if (fs::exists(rel_path)) return rel_path;
    fs::path root = find_workspace_root();
    fs::path candidate = root / rel_path;
    if (fs::exists(candidate)) {
        return candidate.string();
    }
    for (int i = 1; i <= 5; ++i) {
        std::string prefix = "";
        for (int j = 0; j < i; ++j) prefix += "../";
        if (fs::exists(prefix + rel_path)) return prefix + rel_path;
    }
    return rel_path;
}

void test_nmea_conversion() {
    std::cout << "[Test] NMEA coordinate conversion to decimal degrees..." << std::endl;
    // 3723.2475, N -> 37 + 23.2475/60 = 37.38745833
    double lat = GpsParser::nmea_to_decimal_degrees("3723.2475", 'N');
    (void)lat;
    assert(std::abs(lat - 37.387458) < 1e-4);

    // 12202.1195, W -> -(122 + 02.1195/60) = -122.035325
    double lon = GpsParser::nmea_to_decimal_degrees("12202.1195", 'W');
    (void)lon;
    assert(std::abs(lon - (-122.035325)) < 1e-4);

    // Southern hemisphere
    double south_lat = GpsParser::nmea_to_decimal_degrees("3351.5000", 'S');
    (void)south_lat;
    assert(south_lat < 0.0);
    assert(std::abs(south_lat - (-33.858333)) < 1e-4);

    std::cout << "  -> Passed!" << std::endl;
}

void test_nmea_gprmc_parsing() {
    std::cout << "[Test] NMEA $GPRMC sentence parsing..." << std::endl;
    // $GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A
    std::string gprmc = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A";
    auto sample = GpsParser::parse_nmea_sentence(gprmc, 10.5);
    assert(sample.has_value());
    assert(sample->is_valid);
    assert(sample->has_valid_coordinates());
    assert(std::abs(sample->latitude - (48.0 + 7.038 / 60.0)) < 1e-4);
    assert(std::abs(sample->longitude - (11.0 + 31.000 / 60.0)) < 1e-4);
    assert(sample->speed_mps > 0.0); // 22.4 knots * 0.514444 m/s

    // Test void sentence
    std::string gprmc_void = "$GPRMC,123519,V,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A";
    auto sample_void = GpsParser::parse_nmea_sentence(gprmc_void, 10.5);
    assert(!sample_void.has_value() || !sample_void->is_valid);

    std::cout << "  -> Passed!" << std::endl;
}

void test_nmea_gpgga_parsing() {
    std::cout << "[Test] NMEA $GPGGA sentence parsing..." << std::endl;
    // $GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47
    std::string gpgga = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47";
    auto sample = GpsParser::parse_nmea_sentence(gpgga, 12.0);
    assert(sample.has_value());
    assert(sample->is_valid);
    assert(sample->fix_quality == 1);
    assert(std::abs(sample->altitude_m - 545.4) < 1e-3);
    assert(std::abs(sample->hdop - 0.9) < 1e-3);

    std::cout << "  -> Passed!" << std::endl;
}

void test_csv_parsing() {
    std::cout << "[Test] CSV GPS telemetry parsing..." << std::endl;
    std::string csv = 
        "timestamp,latitude,longitude,speed_mps,altitude_m,hdop\n"
        "0.00,37.7749,-122.4194,11.2,15.5,1.0\n"
        "0.50,37.7750,-122.4193,11.4,15.6,0.9\n"
        "1.00,37.7751,-122.4192,11.5,15.7,0.9\n";

    auto samples = GpsParser::parse_csv_string(csv);
    assert(samples.size() == 3);
    assert(std::abs(samples[0].timestamp - 0.0) < 1e-5);
    assert(std::abs(samples[0].latitude - 37.7749) < 1e-4);
    assert(std::abs(samples[0].longitude - (-122.4194)) < 1e-4);
    assert(std::abs(samples[1].speed_mps - 11.4) < 1e-4);
    assert(samples[2].is_valid);

    std::cout << "  -> Passed!" << std::endl;
}

void test_haversine_distance() {
    std::cout << "[Test] Haversine geodesic distance calculation..." << std::endl;
    // Known distance: SF City Hall (37.7792, -122.4192) to Ferry Building (37.7955, -122.3937) ~ 2850 meters
    double d = GpsSynchronizer::haversine_distance_meters(37.7792, -122.4192, 37.7955, -122.3937);
    (void)d;
    assert(d > 2700.0 && d < 3000.0);

    // Zero distance
    double d_zero = GpsSynchronizer::haversine_distance_meters(45.0, 10.0, 45.0, 10.0);
    (void)d_zero;
    assert(d_zero < 1e-4);

    std::cout << "  -> Passed!" << std::endl;
}

void test_gps_synchronizer() {
    std::cout << "[Test] GPS video frame synchronizer and interpolation..." << std::endl;
    std::vector<GpsSample> samples = {
        {0.0, 37.7000, -122.4000, 10.0, 20.0, 1.0, 1, true},
        {1.0, 37.7010, -122.4010, 10.0, 20.0, 1.0, 1, true},
        {2.0, 37.7020, -122.4020, 10.0, 20.0, 1.0, 1, true}
    };

    GpsSynchronizer sync(samples);
    assert(sync.sample_count() == 3);

    // Exact match
    auto match1 = sync.match_frame(1.0);
    assert(match1.matched);
    assert(std::abs(match1.temporal_error_seconds) < 1e-5);
    assert(std::abs(match1.sample.latitude - 37.7010) < 1e-5);
    assert(match1.sync_quality == "EXCELLENT");

    // Interpolation midway (0.5s)
    auto match_interp = sync.match_frame(0.5);
    assert(match_interp.matched);
    assert(std::abs(match_interp.sample.latitude - 37.7005) < 1e-4);
    assert(std::abs(match_interp.sample.longitude - (-122.4005)) < 1e-4);

    // Timestamp before first sample within tolerance (-0.1s, tol=0.5s)
    auto match_before = sync.match_frame(-0.1, 0.5);
    assert(match_before.matched);
    assert(std::abs(match_before.temporal_error_seconds - 0.1) < 1e-4);
    assert(std::abs(match_before.sample.latitude - 37.7000) < 1e-4); // Matches first sample

    // Timestamp after last sample within tolerance (2.2s, tol=0.5s)
    auto match_after = sync.match_frame(2.2, 0.5);
    assert(match_after.matched);
    assert(std::abs(match_after.temporal_error_seconds - 0.2) < 1e-4);
    assert(std::abs(match_after.sample.latitude - 37.7020) < 1e-4); // Matches last sample

    // Missing GPS (empty synchronizer)
    GpsSynchronizer empty_sync;
    auto match_empty = empty_sync.match_frame(1.0);
    assert(!match_empty.matched);
    assert(match_empty.sync_quality == "NONE");

    // Frame outside tolerance (e.g. frame at 10.0s with max tolerance 2.0s)
    auto match_out = sync.match_frame(10.0, 2.0);
    assert(!match_out.matched);
    assert(match_out.sync_quality == "NONE");

    std::cout << "  -> Passed!" << std::endl;
}

void test_file_parsing() {
    std::cout << "[Test] File-based GPS parsing (CSV & NMEA)..." << std::endl;
    std::string csv_path = resolve_test_path("data/demo/demo_gps_telemetry.csv");
    if (fs::exists(csv_path)) {
        auto samples = GpsParser::parse_csv_file(csv_path);
        assert(!samples.empty());
        assert(samples.size() == 60);
        assert(samples[0].has_valid_coordinates());
        std::cout << "  -> Parsed " << samples.size() << " samples from CSV file." << std::endl;
    }

    std::string nmea_path = resolve_test_path("data/demo/demo_gps_telemetry.nmea");
    if (fs::exists(nmea_path)) {
        auto samples = GpsParser::parse_nmea_file(nmea_path);
        assert(!samples.empty());
        assert(samples[0].has_valid_coordinates());
        std::cout << "  -> Parsed " << samples.size() << " valid samples from NMEA file." << std::endl;
    }
    std::cout << "  -> Passed!" << std::endl;
}

int main() {
    std::cout << "=== RUNNING GEOSPATIAL & GPS TELEMETRY UNIT TESTS ===" << std::endl;
    try {
        test_nmea_conversion();
        test_nmea_gprmc_parsing();
        test_nmea_gpgga_parsing();
        test_csv_parsing();
        test_haversine_distance();
        test_gps_synchronizer();
        test_file_parsing();
        std::cout << "\n>>> ALL GEOSPATIAL TESTS PASSED SUCCESSFULLY! <<<" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED with exception: " << e.what() << std::endl;
        return 1;
    }
}
