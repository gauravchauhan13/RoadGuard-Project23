#pragma once

#include <string>
#include <vector>
#include <optional>
#include <cstdint>

namespace roadguard::geospatial {

/**
 * @brief Represents a discrete GPS telemetry observation.
 */
struct GpsSample {
    double timestamp{0.0};      // Timestamp in seconds (relative or epoch)
    double latitude{0.0};       // Degrees [-90.0, +90.0]
    double longitude{0.0};      // Degrees [-180.0, +180.0]
    double speed_mps{0.0};      // Speed in meters per second
    double altitude_m{0.0};     // Altitude in meters above mean sea level
    double hdop{1.0};           // Horizontal Dilution of Precision
    int fix_quality{1};         // 0 = invalid, 1 = GPS fix, 2 = DGPS fix
    bool is_valid{false};

    [[nodiscard]] bool has_valid_coordinates() const noexcept {
        return (latitude >= -90.0 && latitude <= 90.0) &&
               (longitude >= -180.0 && longitude <= 180.0) &&
               !(latitude == 0.0 && longitude == 0.0); // Guard against Null Island
    }
};

/**
 * @brief Result of synchronizing a video frame with GPS telemetry.
 */
struct GeotagMatch {
    bool matched{false};
    GpsSample sample;
    double temporal_error_seconds{0.0}; // abs(frame_ts - matched_gps_ts)
    std::string sync_quality{"NONE"};   // "EXCELLENT", "GOOD", "FAIR", "POOR", "NONE"
    std::string note;
};

/**
 * @brief High-precision NMEA 0183 & CSV GPS sentence parser.
 */
class GpsParser {
public:
    /// Parse CSV telemetry: header with timestamp,latitude,longitude[,speed,altitude]
    static std::vector<GpsSample> parse_csv_file(const std::string& csv_path);
    static std::vector<GpsSample> parse_csv_string(const std::string& csv_content);

    /// Parse single NMEA sentence ($GPRMC or $GPGGA)
    static std::optional<GpsSample> parse_nmea_sentence(const std::string& line, double default_ts = 0.0);

    /// Parse multi-line NMEA log file
    static std::vector<GpsSample> parse_nmea_file(const std::string& nmea_path);
    static std::vector<GpsSample> parse_nmea_string(const std::string& nmea_content);

    /// Convert NMEA coordinate string (ddmm.mmmm or dddmm.mmmm) + hemisphere to decimal degrees
    static double nmea_to_decimal_degrees(const std::string& coord_str, char hemisphere);
};

/**
 * @brief Temporal GPS synchronizer associating video frames with telemetry.
 */
class GpsSynchronizer {
public:
    GpsSynchronizer() = default;
    explicit GpsSynchronizer(std::vector<GpsSample> samples);

    void set_samples(std::vector<GpsSample> samples);

    [[nodiscard]] bool has_telemetry() const noexcept { return !samples_.empty(); }
    [[nodiscard]] size_t sample_count() const noexcept { return samples_.size(); }

    /// Synchronize a video frame timestamp (seconds) with nearest or interpolated GPS sample
    [[nodiscard]] GeotagMatch match_frame(double frame_timestamp_seconds, double max_tolerance_seconds = 3.0) const;

    /// Calculate geodesic distance (Haversine formula) in meters between two lat/lon coordinates
    static double haversine_distance_meters(
        double lat1, double lon1,
        double lat2, double lon2
    ) noexcept;

private:
    std::vector<GpsSample> samples_;
};

} // namespace roadguard::geospatial
