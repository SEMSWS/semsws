// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ObservedTypes.hpp
 * @brief Shared helpers for observed-data type strings and channel names.
 *
 * Central place for:
 *   - ParseObservedType: YAML/HDF5 lowercase string -> ReceiverType
 *   - Channel-name <-> ReceiverType mapping for HDF5 `/receivers/Rxxx/<channel>`
 *   - Vector/scalar kind query
 */

#ifndef SEM_OBSERVED_TYPES_HPP
#define SEM_OBSERVED_TYPES_HPP

#include <mfem.hpp>
#include <string>
#include "common/Types.hpp"

namespace SEM {

// Record keys of the observation file: the receiver type table's short form
// (common/Types.hpp), which YAML, HDF5 and the ASCII/SU file names share.
inline const char* ObservedChannelName(ReceiverType t) {
    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(t);
    if (!info.recorded) {
        MFEM_ABORT("ObservedChannelName: unsupported ReceiverType "
                   << static_cast<int>(t));
    }
    return info.name;
}

inline ReceiverType ParseObservedType(const std::string& s) {
    const ReceiverTypeInfo* info = FindReceiverType(s);
    if (info && info->recorded) return info->type;
    MFEM_ABORT("Unknown observed type: " << s
               << " (valid: " << RecordedReceiverTypeList(", ", true) << ")");
    return ReceiverType::Pressure;
}

inline bool IsVectorObservedType(ReceiverType t) {
    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(t);
    return info.recorded && info.components == ReceiverComponents::Vector;
}

inline bool IsScalarObservedType(ReceiverType t) {
    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(t);
    return info.recorded && info.components == ReceiverComponents::Scalar;
}

}  // namespace SEM

#endif  // SEM_OBSERVED_TYPES_HPP
