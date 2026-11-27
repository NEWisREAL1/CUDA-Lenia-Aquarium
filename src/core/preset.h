// Preset loader: presets/<name>.json (Chakazul params + RLE cells, verbatim).
#pragma once
#include <string>
#include <vector>

#include "core/model.h"

namespace lenia {

// Throws std::runtime_error with a readable message on any problem.
LeniaModel load_preset(const std::string& path);

// "1,1/4" -> {1.0, 0.25}
std::vector<double> parse_fraction_list(const std::string& s);

// Box half-width of kernel k: ceil(r*R).
int kernel_box_radius(const LeniaModel& m, int k);

// Throws if any kernel box (2*rb+1) does not fit in the grid (needed for exact periodic conv).
void validate_model_for_grid(const LeniaModel& m, int nx, int ny);

}  // namespace lenia
