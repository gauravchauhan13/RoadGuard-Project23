#include "roadguard/core/version.hpp"
#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/pipeline.hpp"
#include "roadguard/evaluation/report_exporter.hpp"
#include "roadguard/logging/logger.hpp"

#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;
using namespace roadguard;

static void print_help(const char* prog_name) {
    std::cout << "\n===============================================================================\n";
    std::cout << " Project 23 — RoadGuard: Urban Pothole and Road Damage Assessment System\n";
    std::cout << " Version: " << core::get_version_string() << " (" << core::get_build_configuration() << ")\n";
    std::cout << "===============================================================================\n\n";
    std::cout << "USAGE:\n";
    std::cout << "  " << prog_name << " analyze <image_path> [options]\n";
    std::cout << "  " << prog_name << " --help | -h\n";
    std::cout << "  " << prog_name << " --version | -v\n\n";
    std::cout << "COMMANDS:\n";
    std::cout << "  analyze <image_path>    Execute end-to-end detection, severity assessment,\n";
    std::cout << "                          and priority ranking on a still road image.\n\n";
    std::cout << "OPTIONS:\n";
    std::cout << "  --output, -o <dir>      Output directory for reports (default: outputs/phase10a)\n";
    std::cout << "  --conf <float>          Confidence threshold (default: 0.25)\n";
    std::cout << "  --no-annotated          Disable annotated image generation\n";
    std::cout << "  --no-json               Disable structured JSON report\n";
    std::cout << "  --no-csv                Disable CSV work order export\n";
    std::cout << "  --device <cpu|gpu>      Inference compute device (default: cpu)\n";
    std::cout << "  --help, -h              Display this help menu\n";
    std::cout << "  --version, -v           Display version information\n\n";
    std::cout << "EXAMPLES:\n";
    std::cout << "  " << prog_name << " analyze data/test_sample.jpg\n";
    std::cout << "  " << prog_name << " analyze road_scene.jpg --output reports/ --conf 0.30\n";
    std::cout << "===============================================================================\n\n";
}

int main(int argc, char* argv[]) {
    logging::Logger::init(logging::LogLevel::INFO);

    if (argc < 2) {
        print_help(argv[0]);
        std::cout << "Status: " << core::get_foundation_status() << "\n";
        return EXIT_SUCCESS;
    }

    std::string arg1 = argv[1];

    if (arg1 == "--help" || arg1 == "-h" || arg1 == "help") {
        print_help(argv[0]);
        return EXIT_SUCCESS;
    }

    if (arg1 == "--version" || arg1 == "-v" || arg1 == "version") {
        std::cout << core::get_project_name() << " version " << core::get_version_string() << "\n";
        std::cout << "Build: " << core::get_build_configuration() << "\n";
        std::cout << "Status: " << core::get_foundation_status() << "\n";
        return EXIT_SUCCESS;
    }

    if (arg1 == "analyze") {
        if (argc < 3) {
            std::cerr << "Error: 'analyze' requires an image path.\n";
            std::cerr << "Usage: " << argv[0] << " analyze <image_path> [options]\n";
            return EXIT_FAILURE;
        }

        std::string image_path = argv[2];
        if (!fs::exists(image_path)) {
            std::cerr << "Error: Image file not found: " << image_path << "\n";
            return EXIT_FAILURE;
        }

        vision::PipelineOptions options;
        options.output_directory = "outputs/phase10a";
        options.save_annotated_image = true;
        options.save_json_report = true;
        options.save_csv_report = true;
        options.confidence_threshold = 0.20;
        options.enable_borderline_verification = true;

        // Parse optional arguments
        for (int i = 3; i < argc; ++i) {
            std::string arg = argv[i];
            if ((arg == "--output" || arg == "-o") && i + 1 < argc) {
                options.output_directory = argv[++i];
            } else if (arg == "--conf" && i + 1 < argc) {
                options.confidence_threshold = std::stod(argv[++i]);
            } else if (arg == "--no-borderline-verification") {
                options.enable_borderline_verification = false;
            } else if (arg == "--no-annotated") {
                options.save_annotated_image = false;
            } else if (arg == "--no-json") {
                options.save_json_report = false;
            } else if (arg == "--no-csv") {
                options.save_csv_report = false;
            } else if (arg == "--device" && i + 1 < argc) {
                options.device = argv[++i];
            }
        }

        std::cout << "\n===============================================================================\n";
        std::cout << " RoadGuard Urban Pavement Assessment Engine\n";
        std::cout << " Analyzing: " << image_path << "\n";
        std::cout << " Output Dir: " << options.output_directory << "\n";
        std::cout << " Confidence Threshold: " << options.confidence_threshold << "\n";
        std::cout << " Borderline Verification: " << (options.enable_borderline_verification ? "Active (RC2 Rule B, 0.15 - 0.20)" : "Disabled") << "\n";
        std::cout << "===============================================================================\n";

        vision::RoadGuardPipeline pipeline;
        if (!pipeline.initialize()) {
            std::cerr << "Fatal: Failed to initialize RoadGuard pipeline models.\n";
            return EXIT_FAILURE;
        }

        auto result = pipeline.analyze_image(image_path, options);

        if (!result.system_warnings.empty()) {
            for (const auto& w : result.system_warnings) {
                std::cerr << "Warning/Error: " << w << "\n";
            }
        }

        if (result.image_width == 0 || result.image_height == 0) {
            std::cerr << "Error: Failed to load valid image from " << image_path << "\n";
            return EXIT_FAILURE;
        }

        // Display formatted report to console
        std::cout << evaluation::ReportExporter::format_console_summary(result);

        return EXIT_SUCCESS;
    }

    std::cerr << "Unknown command: " << arg1 << "\n";
    std::cerr << "Run '" << argv[0] << " --help' for usage instructions.\n";
    return EXIT_FAILURE;
}
