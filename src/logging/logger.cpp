#include "roadguard/logging/logger.hpp"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <sstream>

namespace roadguard::logging {

LogLevel Logger::s_min_level = LogLevel::INFO;
std::mutex Logger::s_mutex;

void Logger::init(LogLevel min_level) {
    std::lock_guard<std::mutex> lock(s_mutex);
    s_min_level = min_level;
}

std::string Logger::level_to_string(LogLevel level) {
    switch (level) {
        case LogLevel::TRACE: return "TRACE";
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO:  return "INFO";
        case LogLevel::WARN:  return "WARN";
        case LogLevel::ERROR: return "ERROR";
        default:              return "UNKNOWN";
    }
}

void Logger::log(LogLevel level, std::string_view message) {
    std::lock_guard<std::mutex> lock(s_mutex);
    if (level < s_min_level) {
        return;
    }

    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;

    std::tm time_info{};
#if defined(_MSC_VER)
    localtime_s(&time_info, &in_time_t);
#else
    localtime_r(&in_time_t, &time_info);
#endif

    std::ostringstream ss;
    ss << "[" << std::put_time(&time_info, "%Y-%m-%d %H:%M:%S")
       << "." << std::setfill('0') << std::setw(3) << ms.count() << "] "
       << "[" << level_to_string(level) << "] "
       << message << "\n";

    if (level >= LogLevel::WARN) {
        std::cerr << ss.str();
    } else {
        std::cout << ss.str();
    }
}

void Logger::trace(std::string_view message) { log(LogLevel::TRACE, message); }
void Logger::debug(std::string_view message) { log(LogLevel::DEBUG, message); }
void Logger::info(std::string_view message)  { log(LogLevel::INFO, message); }
void Logger::warn(std::string_view message)  { log(LogLevel::WARN, message); }
void Logger::error(std::string_view message) { log(LogLevel::ERROR, message); }

} // namespace roadguard::logging
