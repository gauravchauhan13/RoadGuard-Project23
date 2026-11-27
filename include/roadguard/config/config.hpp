#pragma once

#include <string>

namespace roadguard::config {

struct AppConfig {
    std::string application_name{"Urban RoadGuard — Project 23"};
    std::string version{"0.2.0-phase2"};
    std::string environment{"development"};
    std::string log_level{"INFO"};
    std::string output_directory{"outputs"};
    std::string models_directory{"models"};
    std::string data_directory{"data"};
};

class ConfigManager {
public:
    static AppConfig get_default_config();
    static bool load_from_file(const std::string& filepath, AppConfig& out_config);
};

} // namespace roadguard::config
