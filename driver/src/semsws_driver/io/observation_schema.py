# SPDX-License-Identifier: GPL-3.0-or-later
"""Observation file 4.0: names. Mirrors `include/config/ObservationSchema.hpp`;
`tests/io/test_observation_schema_consistency.py` keeps the two in sync.

The file is one HDF5 holding the user's description of an acquisition, what
`make_observation` placed on a mesh from it, and the observed values:

    /                    @format_version @dt @t0 @n_samples @space_dim [@mesh_id]
    /input/              the description (positions with their datum, fibres)
      stations/          name (N,), position (N, dim), datum (N,)
      fibres/<name>/     path | channels (n, dim), datum (n,), [origin (dim,)]
                         @gauge_length @gauge_anchor [@channel_spacing
                         @n_channels @first_channel_at] [@origin_datum]
                         [@pulse_length @spatial_average @average_spacing]
    /shots/<id>/
      sources/<k>/       @type @datum, position (dim,) | @channel ("F", k as
                         text "F:k"), f | m, stf, @stf_dt @stf_t0
      data/<key>/        name (R,), data (R, [dim,] n), weight (same shape)
      cc/                a_name a_key a_sub b_name b_key b_sub (Q,), CC (Q, L),
                         @first_lag, weight (Q, L)
    /receivers/          written by make_observation: name, channel (0 for a
                         station), position (placed), kind; das/ row,
                         gauge_ptr, gauge_points, gauge_weights, and per
                         channel direction, arc_length, gauge_length,
                         gauge_length_nominal, gauge_offset; and per shot
                         data/<key>/row, cc/{a,b}_row {a,b}_comp, and
                         sources/<k>/@placed_position.
"""

from __future__ import annotations

FORMAT_VERSION = "4.0"
FORMAT_VERSION_MAJOR = "4"

ATTR_FORMAT_VERSION = "format_version"
ATTR_DT = "dt"
ATTR_T0 = "t0"
ATTR_N_SAMPLES = "n_samples"
ATTR_SPACE_DIM = "space_dim"
ATTR_MESH_ID = "mesh_id"
ATTR_COORDS = "coords"
ATTR_GEOCENTRIC_LATITUDE = "geocentric_latitude"
COORDS_CARTESIAN = "cartesian"
COORDS_GEOGRAPHIC = "geographic"

GROUP_INPUT = "input"
GROUP_STATIONS = "stations"
GROUP_FIBRES = "fibres"
GROUP_SHOTS = "shots"
GROUP_SOURCES = "sources"
GROUP_DATA = "data"
GROUP_CC = "cc"
GROUP_RECEIVERS = "receivers"
GROUP_DAS = "das"

DATASET_NAME = "name"
DATASET_POSITION = "position"
DATASET_DATUM = "datum"
DATASET_PATH = "path"
DATASET_CHANNELS = "channels"
DATASET_ORIGIN = "origin"
DATASET_DATA = "data"
DATASET_WEIGHT = "weight"
DATASET_CHANNEL = "channel"
DATASET_ROW = "row"
DATASET_KIND = "kind"
DATASET_GAUGE_PTR = "gauge_ptr"
DATASET_GAUGE_POINTS = "gauge_points"
DATASET_GAUGE_WEIGHTS = "gauge_weights"
DATASET_DIRECTION = "direction"
DATASET_ARC_LENGTH = "arc_length"
DATASET_GAUGE_LENGTH = "gauge_length"
DATASET_GAUGE_LENGTH_NOMINAL = "gauge_length_nominal"
DATASET_GAUGE_OFFSET = "gauge_offset"
DATASET_F = "f"
DATASET_M = "m"
DATASET_M_RTP = "m_rtp"
DATASET_STF = "stf"
DATASET_CC = "CC"
DATASET_ZNE = "zne"
CC_REF_FIELDS = ("a_name", "a_key", "a_sub", "b_name", "b_key", "b_sub")

ATTR_GAUGE_LENGTH = "gauge_length"
ATTR_GAUGE_ANCHOR = "gauge_anchor"
ATTR_CHANNEL_SPACING = "channel_spacing"
ATTR_N_CHANNELS = "n_channels"
ATTR_FIRST_CHANNEL_AT = "first_channel_at"
ATTR_PULSE_LENGTH = "pulse_length"
ATTR_SPATIAL_AVERAGE = "spatial_average"
ATTR_AVERAGE_SPACING = "average_spacing"
ATTR_ORIGIN_DATUM = "origin_datum"
ATTR_TYPE = "type"
ATTR_DATUM = "datum"
ATTR_CHANNEL = "channel"
ATTR_STF_DT = "stf_dt"
ATTR_STF_T0 = "stf_t0"
ATTR_FIRST_LAG = "first_lag"
ATTR_PLACED_POSITION = "placed_position"
# A cc group's noise model (optional): one power spectrum per pair on a
# uniform frequency axis, and the arrival-time jitter, all three or none.
DATASET_NOISE_PSD_CC = "noise_psd_CC"
ATTR_NOISE_DF = "noise_df"
ATTR_JITTER_VAR = "jitter_var"
ATTR_JITTER_WIDTH = "jitter_width"
ATTR_JITTER_BAND = "jitter_band"

DATUMS = ("absolute", "surface", "seafloor", "ground")
GAUGE_ANCHORS = ("center", "start")
SOURCE_TYPES = ("force", "moment_tensor", "pressure")
KIND_STATION = "station"
KIND_DAS = "das"

KEY_DISP = "DISP"
KEY_VEL = "VEL"
KEY_ACC = "ACC"
KEY_PS = "PS"
KEY_DAS_STRAIN = "DAS_STRAIN"
KEY_DAS_RATE = "DAS_RATE"
VECTOR_KEYS = (KEY_DISP, KEY_VEL, KEY_ACC)
STATION_KEYS = VECTOR_KEYS + (KEY_PS,)
FIBRE_KEYS = (KEY_DAS_STRAIN, KEY_DAS_RATE)
COMPONENTS = ("x", "y", "z")
