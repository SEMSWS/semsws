// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Taper.hpp
 * @brief How much of a surface's relief a node takes, for both meshers
 *
 * Neither mesher puts relief into the element row that touches the surface.
 * Each spreads it over a depth: a node at the surface takes all of it, one
 * `below` beneath takes none, and every element between takes a share -- with
 * nine kilometres of relief over a two hundred and twenty kilometre taper a
 * fifteen kilometre element stretches by four percent, where giving it all to
 * one element is sixty. An internal surface (a seafloor, a Moho) needs a
 * falling limb as well, `above` it, or the material over it rides up with it.
 *
 * The box mesher measures this along z and the sphere mesher along the radius
 * in the frame the mesh was built in; the share is the same function of that
 * one coordinate, written here once.
 */

#ifndef SEM_MESHER_COMMON_TAPER_HPP
#define SEM_MESHER_COMMON_TAPER_HPP

#include <algorithm>

namespace mesher::common {

/**
 * @brief Share of the relief at @a level that a node at @a c takes, 0..1.
 *
 * One at the surface, falling linearly to zero @a below beneath it and, when
 * @a above is positive, @a above over it. With @a above zero there is no
 * falling limb and everything over the surface takes all of it -- the free
 * surface, where nothing is over it but nodes a rounding error above.
 *
 * @param below  how far beneath the surface the taper reaches; zero or less
 *               turns it off
 */
template <typename T>
inline T TaperShare(T c, T level, T below, T above) {
    if (below <= T(0)) { return T(0); }
    const T bottom = level - below;
    if (c <= bottom) { return T(0); }
    T share = std::min(T(1), (c - bottom) / (level - bottom));
    if (above > T(0) && c > level) {
        share = std::max(T(0), std::min(share, (level + above - c) / above));
    }
    return share;
}

}  // namespace mesher::common

#endif  // SEM_MESHER_COMMON_TAPER_HPP
