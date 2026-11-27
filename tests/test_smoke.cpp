#include "roadguard/core/version.hpp"
#include "roadguard/config/config.hpp"
#include "roadguard/logging/logger.hpp"
#include <iostream>
#include <cassert>
#include <cstdlib>

int main() {
    std::cout << "[SMOKE TEST] Initializing Project 23 smoke verification...\n";

    // 1. Verify core library linking and identity
    std::string proj_name = roadguard::core::get_project_name();
    assert(!proj_name.empty());
    assert(proj_name == "Urban RoadGuard — Project 23");
    std::cout << "[PASS] Core library linked. Project: " << proj_name << "\n";

    std::string version = roadguard::core::get_version_string();
    assert(!version.empty());
    assert(version == "0.2.0-phase2");
    std::cout << "[PASS] Version verified: " << version << "\n";

    std::string build_type = roadguard::core::get_build_configuration();
    assert(!build_type.empty());
    std::cout << "[PASS] Build configuration: " << build_type << "\n";

    std::string status = roadguard::core::get_foundation_status();
    assert(status == "repository foundation operational");
    std::cout << "[PASS] Foundation status verified: " << status << "\n";

    // 2. Verify configuration defaults
    auto default_cfg = roadguard::config::ConfigManager::get_default_config();
    assert(!default_cfg.application_name.empty());
    assert(!default_cfg.version.empty());
    assert(default_cfg.log_level == "INFO");
    assert(default_cfg.output_directory == "outputs");
    std::cout << "[PASS] Default configuration structure valid.\n";

    // 3. Verify logging functionality across all levels
    roadguard::logging::Logger::init(roadguard::logging::LogLevel::TRACE);
    roadguard::logging::Logger::trace("Smoke test TRACE message");
    roadguard::logging::Logger::debug("Smoke test DEBUG message");
    roadguard::logging::Logger::info("Smoke test INFO message");
    roadguard::logging::Logger::warn("Smoke test WARN message");
    roadguard::logging::Logger::error("Smoke test ERROR message");
    std::cout << "[PASS] Structured logger executed cleanly across all levels.\n";

    std::cout << "[ALL SMOKE TESTS PASSED SUCCESSFULLY]\n";
    return EXIT_SUCCESS;
}
