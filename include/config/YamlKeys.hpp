// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file YamlKeys.hpp
 * @brief Strict-key guard shared by the config readers.
 */
#pragma once

#include <yaml-cpp/yaml.h>

#include <set>
#include <sstream>
#include <string>

namespace SEM {

/// Reject any key in `node` that is not present in `allowed`. Used as a
/// strict-key guard by block-level parsers/validators so typos, renamed
/// keys, and removed-legacy forms become hard errors instead of silent
/// no-ops. Returns false and writes to `error_msg` on the first unknown
/// key; leaves `error_msg` untouched on success. When `node` is not a
/// mapping (scalar / null / sequence) there are no keys to check and the
/// function trivially succeeds.
inline bool CheckKnownKeys(const YAML::Node& node,
                           const std::set<std::string>& allowed,
                           const std::string& context,
                           std::string& error_msg) {
    if (!node || !node.IsMap()) return true;
    for (const auto& kv : node) {
        const std::string key = kv.first.as<std::string>();
        if (!allowed.count(key)) {
            std::ostringstream oss;
            oss << "Unknown key `" << key << "` in " << context << " (allowed: ";
            bool first = true;
            for (const auto& k : allowed) {
                if (!first) oss << ", ";
                oss << k;
                first = false;
            }
            oss << ")";
            error_msg = oss.str();
            return false;
        }
    }
    return true;
}

}  // namespace SEM
