#include "roadguard/core/version.hpp"

namespace roadguard::core {

std::string get_project_name() {
    return "Urban RoadGuard — Project 23";
}

std::string get_version_string() {
    return "0.2.0-phase2";
}

std::string get_build_configuration() {
#if defined(_DEBUG) || !defined(NDEBUG)
    return "Debug";
#else
    return "Release";
#endif
}

std::string get_foundation_status() {
    return "repository foundation operational";
}

} // namespace roadguard::core
