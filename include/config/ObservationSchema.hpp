// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ObservationSchema.hpp
 * @brief Names of the observation file, format 4.0.
 *
 * Declared twice: here and in driver/src/semsws_driver/io/observation_schema.py,
 * which documents the layout; driver/tests/io/test_observation_schema_consistency.py
 * keeps the two equal. The file holds the user's description of an acquisition
 * (/input), what make_observation placed from it on a mesh (/receivers, rows,
 * placed positions, @mesh_id), and the observed records.
 */

#ifndef SEM_CONFIG_OBSERVATION_SCHEMA_HPP
#define SEM_CONFIG_OBSERVATION_SCHEMA_HPP

namespace SEM::ObservationSchema {

inline constexpr const char* kFormatVersion = "4.0";
inline constexpr const char* kFormatVersionMajor = "4";

inline constexpr const char* kAttrFormatVersion = "format_version";
inline constexpr const char* kAttrDt = "dt";
inline constexpr const char* kAttrT0 = "t0";
inline constexpr const char* kAttrNSamples = "n_samples";
inline constexpr const char* kAttrSpaceDim = "space_dim";
inline constexpr const char* kAttrMeshId = "mesh_id";
inline constexpr const char* kAttrCoords = "coords";
inline constexpr const char* kAttrGeocentricLatitude = "geocentric_latitude";
inline constexpr const char* kCoordsCartesian = "cartesian";
inline constexpr const char* kCoordsGeographic = "geographic";

inline constexpr const char* kGroupInput = "input";
inline constexpr const char* kGroupStations = "stations";
inline constexpr const char* kGroupFibres = "fibres";
inline constexpr const char* kGroupShots = "shots";
inline constexpr const char* kGroupSources = "sources";
inline constexpr const char* kGroupData = "data";
inline constexpr const char* kGroupCc = "cc";
inline constexpr const char* kGroupReceivers = "receivers";
inline constexpr const char* kGroupDas = "das";

inline constexpr const char* kDatasetName = "name";
inline constexpr const char* kDatasetChannel = "channel";
inline constexpr const char* kDatasetPosition = "position";
inline constexpr const char* kDatasetDatum = "datum";
inline constexpr const char* kDatasetPath = "path";
inline constexpr const char* kDatasetChannels = "channels";
inline constexpr const char* kDatasetOrigin = "origin";
inline constexpr const char* kDatasetData = "data";
inline constexpr const char* kDatasetWeight = "weight";
inline constexpr const char* kDatasetRow = "row";
inline constexpr const char* kDatasetKind = "kind";
inline constexpr const char* kDatasetGaugePtr = "gauge_ptr";
inline constexpr const char* kDatasetGaugePoints = "gauge_points";
inline constexpr const char* kDatasetGaugeWeights = "gauge_weights";
inline constexpr const char* kDatasetDirection = "direction";
inline constexpr const char* kDatasetArcLength = "arc_length";
inline constexpr const char* kDatasetGaugeLength = "gauge_length";
inline constexpr const char* kDatasetGaugeLengthNominal = "gauge_length_nominal";
inline constexpr const char* kDatasetGaugeOffset = "gauge_offset";
inline constexpr const char* kDatasetF = "f";
inline constexpr const char* kDatasetM = "m";
inline constexpr const char* kDatasetMRtp = "m_rtp";
inline constexpr const char* kDatasetStf = "stf";
inline constexpr const char* kDatasetCc = "CC";
inline constexpr const char* kDatasetZne = "zne";

inline constexpr const char* kAttrGaugeLength = "gauge_length";
inline constexpr const char* kAttrGaugeAnchor = "gauge_anchor";
inline constexpr const char* kAttrChannelSpacing = "channel_spacing";
inline constexpr const char* kAttrNChannels = "n_channels";
inline constexpr const char* kAttrFirstChannelAt = "first_channel_at";
// What the interrogator adds to a fibre's gauges (DasResponse); absent: none.
inline constexpr const char* kAttrPulseLength = "pulse_length";
inline constexpr const char* kAttrSpatialAverage = "spatial_average";
inline constexpr const char* kAttrAverageSpacing = "average_spacing";
inline constexpr const char* kAttrOriginDatum = "origin_datum";
inline constexpr const char* kAttrType = "type";
inline constexpr const char* kAttrDatum = "datum";
inline constexpr const char* kAttrChannel = "channel";
inline constexpr const char* kAttrStfDt = "stf_dt";
inline constexpr const char* kAttrStfT0 = "stf_t0";
inline constexpr const char* kAttrFirstLag = "first_lag";
inline constexpr const char* kAttrPlacedPosition = "placed_position";
// A cc group's noise model (optional): one power spectrum per pair on a
// uniform frequency axis, and the arrival-time jitter, all three or none.
inline constexpr const char* kDatasetNoisePsdCc = "noise_psd_CC";
inline constexpr const char* kAttrNoiseDf = "noise_df";
inline constexpr const char* kAttrJitterVar = "jitter_var";
inline constexpr const char* kAttrJitterWidth = "jitter_width";
inline constexpr const char* kAttrJitterBand = "jitter_band";

inline constexpr const char* kKindStation = "station";
inline constexpr const char* kKindDas = "das";

}  // namespace SEM::ObservationSchema

#endif  // SEM_CONFIG_OBSERVATION_SCHEMA_HPP
