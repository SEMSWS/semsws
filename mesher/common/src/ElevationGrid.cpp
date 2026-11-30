// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/common/ElevationGrid.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace mesher::common {

namespace {

/// Next line with content on it. Blank lines and `#` comments are skipped, as
/// the material grid reader does.
bool NextDataLine(std::istream& in, std::string& line) {
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        if (line[first] == '#') continue;
        return true;
    }
    return false;
}

}  // namespace

void ElevationGrid::Set(std::vector<real_t> values, int nx, int ny,
                         real_t dx, real_t dy, real_t x0, real_t y0) {
    values_ = std::move(values);
    nx_ = nx;
    ny_ = ny;
    dx_ = dx;
    dy_ = dy;
    x0_ = x0;
    y0_ = y0;
}

std::string ElevationGrid::Read(const std::string& path, int dim) {
    std::ifstream file(path);
    if (!file.is_open()) return "cannot open " + path;

    const bool profile = (dim == 2);
    std::string line;
    std::ostringstream err;

    if (!NextDataLine(file, line)) return path + ": no header";
    {
        std::istringstream iss(line);
        if (profile) {
            if (!(iss >> nx_)) return path + ": expected `nx`";
            ny_ = 1;
        } else if (!(iss >> nx_ >> ny_)) {
            return path + ": expected `nx ny`";
        }
    }
    if (!NextDataLine(file, line)) return path + ": no spacing line";
    {
        std::istringstream iss(line);
        if (profile) {
            if (!(iss >> dx_)) return path + ": expected `dx`";
            dy_ = 1.0;
        } else if (!(iss >> dx_ >> dy_)) {
            return path + ": expected `dx dy`";
        }
    }
    if (!NextDataLine(file, line)) return path + ": no origin line";
    {
        std::istringstream iss(line);
        if (profile) {
            if (!(iss >> x0_)) return path + ": expected `x0`";
            y0_ = 0.0;
        } else if (!(iss >> x0_ >> y0_)) {
            return path + ": expected `x0 y0`";
        }
    }

    if (nx_ < 2 || ny_ < 1) {
        err << path << ": needs at least two points along x, got nx=" << nx_;
        return err.str();
    }
    if (dx_ <= 0.0 || dy_ <= 0.0) {
        err << path << ": spacing must be positive, got dx=" << dx_
            << " dy=" << dy_;
        return err.str();
    }

    const std::size_t want = static_cast<std::size_t>(nx_) * ny_;
    values_.clear();
    values_.reserve(want);
    real_t v;
    while (values_.size() < want) {
        if (!(file >> v)) break;
        values_.push_back(v);
    }
    if (values_.size() != want) {
        err << path << ": header asks for " << want << " values, found "
            << values_.size();
        return err.str();
    }
    return {};
}

real_t ElevationGrid::At(real_t x, real_t y) const {
    if (values_.empty()) return 0.0;

    auto axis = [](real_t p, real_t p0, real_t d, int n, int& i, real_t& t) {
        const real_t s = (p - p0) / d;
        if (s <= 0.0) { i = 0; t = 0.0; return; }
        if (s >= n - 1) { i = std::max(0, n - 2); t = 1.0; return; }
        i = static_cast<int>(s);
        if (i > n - 2) i = n - 2;
        t = s - i;
    };

    int i = 0, j = 0;
    real_t tx = 0.0, ty = 0.0;
    axis(x, x0_, dx_, nx_, i, tx);
    const auto at = [&](int a, int b) {
        return values_[static_cast<std::size_t>(b) * nx_ + a];
    };
    if (ny_ <= 1) {
        return (1 - tx) * at(i, 0) + tx * at(i + 1, 0);
    }
    axis(y, y0_, dy_, ny_, j, ty);
    const real_t a = (1 - tx) * at(i, j)     + tx * at(i + 1, j);
    const real_t b = (1 - tx) * at(i, j + 1) + tx * at(i + 1, j + 1);
    return (1 - ty) * a + ty * b;
}

void ElevationGrid::Range(real_t& lo, real_t& hi) const {
    if (values_.empty()) { lo = hi = 0.0; return; }
    const auto mm = std::minmax_element(values_.begin(), values_.end());
    lo = *mm.first;
    hi = *mm.second;
}

std::string ElevationGrid::Smooth(real_t sigma) {
    std::ostringstream note;
    if (values_.empty()) return "no grid to smooth";

    const real_t finest = (ny_ > 1) ? std::min(dx_, dy_) : dx_;
    if (sigma <= 0.5 * finest) {
        note << "no smoothing: sigma " << sigma << " m is at or below half the "
             << "grid spacing " << finest << " m, so the grid already carries "
                "nothing shorter than the filter would remove";
        return note.str();
    }

    // Separable, truncated at three sigma. Beyond that a Gaussian has 1.1e-4 of
    // its peak, which is below what the width was chosen to leave anyway.
    auto kernel = [&](real_t spacing) {
        const int reach = std::max(1, static_cast<int>(
            std::ceil(3.0 * sigma / spacing)));
        std::vector<real_t> k(2 * reach + 1);
        real_t sum = 0.0;
        for (int t = -reach; t <= reach; ++t) {
            const real_t d = t * spacing;
            k[t + reach] = std::exp(-0.5 * (d * d) / (sigma * sigma));
            sum += k[t + reach];
        }
        for (real_t& w : k) w /= sum;
        return k;
    };

    // Edges clamp, matching how the grid is read outside its own extent. A
    // zero-padded edge would pull the boundary elevation towards nothing.
    const std::vector<real_t> kx = kernel(dx_);
    const int rx = static_cast<int>(kx.size()) / 2;
    std::vector<real_t> tmp(values_.size());
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            real_t acc = 0.0;
            for (int t = -rx; t <= rx; ++t) {
                const int s = std::clamp(i + t, 0, nx_ - 1);
                acc += kx[t + rx] * values_[static_cast<std::size_t>(j) * nx_ + s];
            }
            tmp[static_cast<std::size_t>(j) * nx_ + i] = acc;
        }
    }

    if (ny_ > 1) {
        const std::vector<real_t> ky = kernel(dy_);
        const int ry = static_cast<int>(ky.size()) / 2;
        std::vector<real_t> out(values_.size());
        for (int j = 0; j < ny_; ++j) {
            for (int i = 0; i < nx_; ++i) {
                real_t acc = 0.0;
                for (int t = -ry; t <= ry; ++t) {
                    const int s = std::clamp(j + t, 0, ny_ - 1);
                    acc += ky[t + ry] * tmp[static_cast<std::size_t>(s) * nx_ + i];
                }
                out[static_cast<std::size_t>(j) * nx_ + i] = acc;
            }
        }
        values_ = std::move(out);
    } else {
        values_ = std::move(tmp);
    }

    real_t lo, hi;
    Range(lo, hi);
    note << "smoothed with sigma " << sigma << " m (reach " << rx
         << " samples), relief now " << lo << " to " << hi << " m";
    return note.str();
}

}  // namespace mesher::common
