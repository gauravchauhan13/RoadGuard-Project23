#include "roadguard/geospatial/gps_telemetry.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <iostream>
#include <iomanip>

namespace roadguard::geospatial {

static constexpr double PI = 3.14159265358979323846;
static constexpr double DEG2RAD = PI / 180.0;
static constexpr double EARTH_RADIUS_M = 6371000.0;
static constexpr double KNOTS_TO_MPS = 0.51444444444;

static std::vector<std::string> split_string(const std::string& str, char delim) {
    std::vector<std::string> tokens;
    std::stringstream ss(str);
    std::string token;
    while (std::getline(ss, token, delim)) {
        tokens.push_back(token);
    }
    return tokens;
}

static std::string trim_string(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

double GpsParser::nmea_to_decimal_degrees(const std::string& coord_str, char hemisphere) {
    if (coord_str.empty()) return 0.0;

    double raw = 0.0;
    try {
        raw = std::stod(coord_str);
    } catch (...) {
        return 0.0;
    }

    // ddmm.mmmm or dddmm.mmmm
    double degrees = std::floor(raw / 100.0);
    double minutes = raw - (degrees * 100.0);
    double decimal = degrees + (minutes / 60.0);

    if (hemisphere == 'S' || hemisphere == 's' || hemisphere == 'W' || hemisphere == 'w') {
        decimal = -decimal;
    }
    return decimal;
}

std::optional<GpsSample> GpsParser::parse_nmea_sentence(const std::string& line, double default_ts) {
    std::string trimmed = trim_string(line);
    if (trimmed.empty() || trimmed[0] != '$') return std::nullopt;

    // Strip checksum if present (*hh)
    size_t star_pos = trimmed.find('*');
    std::string payload = (star_pos != std::string::npos) ? trimmed.substr(0, star_pos) : trimmed;

    auto tokens = split_string(payload, ',');
    if (tokens.empty()) return std::nullopt;

    const std::string& sentence_id = tokens[0];

    // 1. $GPRMC / $GNRMC
    if (sentence_id == "$GPRMC" || sentence_id == "$GNRMC") {
        if (tokens.size() < 7) return std::nullopt;

        std::string status = tokens[2];
        if (status != "A" && status != "a") { // V = Navigation receiver warning
            return std::nullopt;
        }

        std::string lat_str = tokens[3];
        char lat_hemi = tokens[4].empty() ? 'N' : tokens[4][0];
        std::string lon_str = tokens[5];
        char lon_hemi = tokens[6].empty() ? 'E' : tokens[6][0];

        double lat = nmea_to_decimal_degrees(lat_str, lat_hemi);
        double lon = nmea_to_decimal_degrees(lon_str, lon_hemi);

        double speed_mps = 0.0;
        if (tokens.size() > 7 && !tokens[7].empty()) {
            try {
                speed_mps = std::stod(tokens[7]) * KNOTS_TO_MPS;
            } catch (...) {}
        }

        GpsSample sample;
        sample.timestamp = default_ts;
        sample.latitude = lat;
        sample.longitude = lon;
        sample.speed_mps = speed_mps;
        sample.fix_quality = 1;
        sample.is_valid = sample.has_valid_coordinates();
        return sample;
    }

    // 2. $GPGGA / $GNGGA
    if (sentence_id == "$GPGGA" || sentence_id == "$GNGGA") {
        if (tokens.size() < 10) return std::nullopt;

        int fix = 0;
        if (!tokens[6].empty()) {
            try { fix = std::stoi(tokens[6]); } catch (...) {}
        }
        if (fix == 0) return std::nullopt; // 0 = invalid

        std::string lat_str = tokens[2];
        char lat_hemi = tokens[3].empty() ? 'N' : tokens[3][0];
        std::string lon_str = tokens[4];
        char lon_hemi = tokens[5].empty() ? 'E' : tokens[5][0];

        double lat = nmea_to_decimal_degrees(lat_str, lat_hemi);
        double lon = nmea_to_decimal_degrees(lon_str, lon_hemi);

        double hdop = 1.0;
        if (!tokens[8].empty()) {
            try { hdop = std::stod(tokens[8]); } catch (...) {}
        }

        double alt = 0.0;
        if (!tokens[9].empty()) {
            try { alt = std::stod(tokens[9]); } catch (...) {}
        }

        GpsSample sample;
        sample.timestamp = default_ts;
        sample.latitude = lat;
        sample.longitude = lon;
        sample.altitude_m = alt;
        sample.hdop = hdop;
        sample.fix_quality = fix;
        sample.is_valid = sample.has_valid_coordinates();
        return sample;
    }

    return std::nullopt;
}

std::vector<GpsSample> GpsParser::parse_csv_string(const std::string& csv_content) {
    std::vector<GpsSample> samples;
    std::stringstream ss(csv_content);
    std::string line;

    bool header_processed = false;
    int idx_ts = 0, idx_lat = 1, idx_lon = 2, idx_spd = -1, idx_alt = -1;

    double fallback_time = 0.0;

    while (std::getline(ss, line)) {
        line = trim_string(line);
        if (line.empty() || line[0] == '#') continue;

        auto tokens = split_string(line, ',');
        if (tokens.size() < 3) continue;

        if (!header_processed) {
            header_processed = true;
            // Detect header columns if present
            std::string t0_lower = tokens[0];
            std::transform(t0_lower.begin(), t0_lower.end(), t0_lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (t0_lower.find("time") != std::string::npos || t0_lower.find("lat") != std::string::npos) {
                for (size_t i = 0; i < tokens.size(); ++i) {
                    std::string c = tokens[i];
                    std::transform(c.begin(), c.end(), c.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
                    if (c.find("time") != std::string::npos || c.find("sec") != std::string::npos) idx_ts = static_cast<int>(i);
                    else if (c.find("lat") != std::string::npos) idx_lat = static_cast<int>(i);
                    else if (c.find("lon") != std::string::npos) idx_lon = static_cast<int>(i);
                    else if (c.find("speed") != std::string::npos || c.find("spd") != std::string::npos) idx_spd = static_cast<int>(i);
                    else if (c.find("alt") != std::string::npos) idx_alt = static_cast<int>(i);
                }
                continue;
            }
        }

        try {
            double ts = std::stod(tokens[idx_ts]);
            double lat = std::stod(tokens[idx_lat]);
            double lon = std::stod(tokens[idx_lon]);

            GpsSample s;
            s.timestamp = ts;
            s.latitude = lat;
            s.longitude = lon;
            if (idx_spd >= 0 && static_cast<size_t>(idx_spd) < tokens.size()) {
                s.speed_mps = std::stod(tokens[idx_spd]);
            }
            if (idx_alt >= 0 && static_cast<size_t>(idx_alt) < tokens.size()) {
                s.altitude_m = std::stod(tokens[idx_alt]);
            }
            s.fix_quality = 1;
            s.is_valid = s.has_valid_coordinates();
            if (s.is_valid) {
                samples.push_back(s);
            }
        } catch (...) {
            // Skip invalid line
        }
        fallback_time += 1.0;
    }
    return samples;
}

std::vector<GpsSample> GpsParser::parse_csv_file(const std::string& csv_path) {
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) return {};
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    return parse_csv_string(buffer.str());
}

std::vector<GpsSample> GpsParser::parse_nmea_string(const std::string& nmea_content) {
    std::vector<GpsSample> samples;
    std::stringstream ss(nmea_content);
    std::string line;
    double auto_time = 0.0;

    while (std::getline(ss, line)) {
        auto sample = parse_nmea_sentence(line, auto_time);
        if (sample && sample->is_valid) {
            samples.push_back(*sample);
            auto_time += 1.0; // Increment default timestamp by 1s if relative
        }
    }
    return samples;
}

std::vector<GpsSample> GpsParser::parse_nmea_file(const std::string& nmea_path) {
    std::ifstream ifs(nmea_path);
    if (!ifs.is_open()) return {};
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    return parse_nmea_string(buffer.str());
}

GpsSynchronizer::GpsSynchronizer(std::vector<GpsSample> samples) {
    set_samples(std::move(samples));
}

void GpsSynchronizer::set_samples(std::vector<GpsSample> samples) {
    samples_ = std::move(samples);
    std::sort(samples_.begin(), samples_.end(), [](const GpsSample& a, const GpsSample& b) {
        return a.timestamp < b.timestamp;
    });
}

double GpsSynchronizer::haversine_distance_meters(
    double lat1, double lon1,
    double lat2, double lon2
) noexcept {
    double dlat = (lat2 - lat1) * DEG2RAD;
    double dlon = (lon2 - lon1) * DEG2RAD;

    double a = std::sin(dlat * 0.5) * std::sin(dlat * 0.5) +
               std::cos(lat1 * DEG2RAD) * std::cos(lat2 * DEG2RAD) *
               std::sin(dlon * 0.5) * std::sin(dlon * 0.5);

    double c = 2.0 * std::atan2(std::sqrt(a), std::sqrt(std::max(0.0, 1.0 - a)));
    return EARTH_RADIUS_M * c;
}

GeotagMatch GpsSynchronizer::match_frame(double frame_timestamp_seconds, double max_tolerance_seconds) const {
    GeotagMatch match;
    if (samples_.empty()) {
        match.matched = false;
        match.sync_quality = "NONE";
        match.note = "No GPS telemetry loaded.";
        return match;
    }

    // Binary search for nearest sample
    auto it = std::lower_bound(samples_.begin(), samples_.end(), frame_timestamp_seconds,
        [](const GpsSample& s, double t) { return s.timestamp < t; });

    const GpsSample* best_sample = nullptr;
    double min_error = 1e9;

    if (it != samples_.end()) {
        double err = std::abs(it->timestamp - frame_timestamp_seconds);
        if (err < min_error) {
            min_error = err;
            best_sample = &(*it);
        }
    }
    if (it != samples_.begin()) {
        auto prev = std::prev(it);
        double err = std::abs(prev->timestamp - frame_timestamp_seconds);
        if (err < min_error) {
            min_error = err;
            best_sample = &(*prev);
        }
    }

    if (!best_sample || min_error > max_tolerance_seconds) {
        match.matched = false;
        match.temporal_error_seconds = min_error;
        match.sync_quality = "NONE";
        match.note = "Nearest GPS observation exceeds maximum temporal tolerance.";
        return match;
    }

    match.matched = true;
    match.temporal_error_seconds = min_error;

    // Linear interpolation if bracketed by two valid samples
    if (it != samples_.begin() && it != samples_.end()) {
        auto prev = std::prev(it);
        double span = it->timestamp - prev->timestamp;
        if (span > 0.01 && span < 3.0) {
            double alpha = (frame_timestamp_seconds - prev->timestamp) / span;
            alpha = std::clamp(alpha, 0.0, 1.0);

            match.sample.timestamp = frame_timestamp_seconds;
            match.sample.latitude = prev->latitude + alpha * (it->latitude - prev->latitude);
            match.sample.longitude = prev->longitude + alpha * (it->longitude - prev->longitude);
            match.sample.speed_mps = prev->speed_mps + alpha * (it->speed_mps - prev->speed_mps);
            match.sample.altitude_m = prev->altitude_m + alpha * (it->altitude_m - prev->altitude_m);
            match.sample.hdop = std::max(prev->hdop, it->hdop);
            match.sample.fix_quality = std::min(prev->fix_quality, it->fix_quality);
            match.sample.is_valid = true;
        } else {
            match.sample = *best_sample;
        }
    } else {
        match.sample = *best_sample;
    }

    // Quality categorization
    if (min_error <= 0.10) {
        match.sync_quality = "EXCELLENT";
    } else if (min_error <= 0.50) {
        match.sync_quality = "GOOD";
    } else if (min_error <= 1.50) {
        match.sync_quality = "FAIR";
    } else {
        match.sync_quality = "POOR";
    }

    std::ostringstream oss;
    oss << "Synchronized to GPS with temporal error " << std::fixed << std::setprecision(3) 
        << (min_error * 1000.0) << " ms (" << match.sync_quality << ").";
    match.note = oss.str();
    return match;
}

} // namespace roadguard::geospatial
