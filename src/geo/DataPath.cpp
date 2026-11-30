// SPDX-License-Identifier: GPL-3.0-or-later
#include "geo/DataPath.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace SEM {
namespace Geo {

namespace {

std::vector<std::string> Candidates(const std::string& name) {
    std::vector<std::string> out;
    if (const char* root = std::getenv("SEMSWS_DATA")) {
        out.push_back(std::string(root) + "/" + name);
    }
#ifdef SEM_INSTALL_DATA_DIR
    out.push_back(std::string(SEM_INSTALL_DATA_DIR) + "/" + name);
#endif
    // A build tree, run from anywhere sensible inside it.
    for (const char* up : {"data", "../data", "../../data", "../../../data",
                           "../../../../data"}) {
        out.push_back(std::string(up) + "/" + name);
    }
    return out;
}

}  // namespace

std::string FindBundledData(const std::string& name, const std::string& probe) {
    for (const std::string& dir : Candidates(name)) {
        std::ifstream in(dir + "/" + probe);
        if (in) { return dir; }
    }
    return std::string();
}

std::string BundledCrust1() {
    const std::string dir = FindBundledData("crust1.0", "crust1.bnds");
    if (!dir.empty()) { return dir; }

    std::ostringstream why;
    why << "CRUST1.0 was not found. It is not shipped with semsws: "
           "scripts/fetch_crust1.sh downloads it into data/crust1.0. Looked "
           "in:";
    for (const std::string& d : Candidates("crust1.0")) { why << "\n    " << d; }
    why << "\nSet SEMSWS_DATA to the directory holding crust1.0, or give the "
           "path instead of the name.";
    throw std::runtime_error(why.str());
}

}  // namespace Geo
}  // namespace SEM
