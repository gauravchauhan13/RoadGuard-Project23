#pragma once

#include <string>
#include <string_view>
#include <mutex>

namespace roadguard::logging {

enum class LogLevel {
    TRACE,
    DEBUG,
    INFO,
    WARN,
    ERROR
};

class Logger {
public:
    static void init(LogLevel min_level = LogLevel::INFO);
    static void log(LogLevel level, std::string_view message);
    static void trace(std::string_view message);
    static void debug(std::string_view message);
    static void info(std::string_view message);
    static void warn(std::string_view message);
    static void error(std::string_view message);
    static std::string level_to_string(LogLevel level);

private:
    static LogLevel s_min_level;
    static std::mutex s_mutex;
};

} // namespace roadguard::logging
