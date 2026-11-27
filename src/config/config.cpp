#include "roadguard/config/config.hpp"
#include <fstream>
#include <sstream>
#include <iostream>

namespace roadguard::config {

AppConfig ConfigManager::get_default_config() {
    return AppConfig{};
}

bool ConfigManager::load_from_file(const std::string& filepath, AppConfig& out_config) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        return false;
    }

    // Lightweight parsing of JSON key-values for Phase 2 without requiring external dependencies
    std::string line;
    while (std::getline(file, line)) {
        auto extract_value = [](const std::string& l, const std::string& key) -> std::string {
            auto pos = l.find("\"" + key + "\"");
            if (pos == std::string::npos) return "";
            auto colon = l.find(':', pos);
            if (colon == std::string::npos) return "";
            auto first_quote = l.find('\"', colon);
            if (first_quote == std::string::npos) return "";
            auto second_quote = l.find('\"', first_quote + 1);
            if (second_quote == std::string::npos) return "";
            return l.substr(first_quote + 1, second_quote - first_quote - 1);
        };

        std::string val;
        if (!(val = extract_value(line, "name")).empty()) out_config.application_name = val;
        if (!(val = extract_value(line, "version")).empty()) out_config.version = val;
        if (!(val = extract_value(line, "environment")).empty()) out_config.environment = val;
        if (!(val = extract_value(line, "level")).empty()) out_config.log_level = val;
        if (!(val = extract_value(line, "output_directory")).empty()) out_config.output_directory = val;
        if (!(val = extract_value(line, "models_directory")).empty()) out_config.models_directory = val;
        if (!(val = extract_value(line, "data_directory")).empty()) out_config.data_directory = val;
    }

    return true;
}

} // namespace roadguard::config
