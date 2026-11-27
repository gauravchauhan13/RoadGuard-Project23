#pragma once

#include "roadguard/core/domain_types.hpp"
#include <string>
#include <vector>

namespace roadguard::evaluation {

/**
 * @brief Structured Report Exporter for Municipal Public Works Departments.
 * 
 * Produces schema-compliant JSON inspection reports and flattened CSV work orders.
 */
class ReportExporter {
public:
    /// Export analysis result to machine-readable JSON
    static bool export_json(
        const std::string& output_path,
        const core::ImageAnalysisResult& result,
        bool pretty_print = true
    );

    /// Export analysis result to flattened CSV for spreadsheet/GIS import
    static bool export_csv(
        const std::string& output_path,
        const core::ImageAnalysisResult& result
    );

    /// Format summary metrics as a human-readable console string
    [[nodiscard]] static std::string format_console_summary(
        const core::ImageAnalysisResult& result
    );
};

} // namespace roadguard::evaluation
