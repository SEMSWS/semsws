// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DataPath.hpp
 * @brief Where the datasets under `data/` actually are
 *
 * `crust1` is a name, the way `prem` is. A config should not have to say where
 * a bundled dataset lives, and a config that does say is a config that breaks
 * when the run moves to a cluster.
 *
 * The search is deliberate rather than clever: an environment variable for
 * anyone who keeps the data elsewhere, then the install prefix, then the
 * source tree relative to the working directory, so a build tree and an
 * installed copy both work without being told which they are.
 */

#ifndef SEM_GEO_DATA_PATH_HPP
#define SEM_GEO_DATA_PATH_HPP

#include <string>

namespace SEM {
namespace Geo {

/**
 * @brief The directory a bundled dataset is in.
 *
 * @param name  the dataset's directory name under `data/`, such as `crust1.0`
 * @param probe a file that must exist inside it, so a directory that happens
 *              to have the right name but not the data is not mistaken for it
 * @return the directory, or empty when it is nowhere this knows to look
 */
std::string FindBundledData(const std::string& name, const std::string& probe);

/**
 * @brief CRUST1.0, which scripts/fetch_crust1.sh puts in `data/crust1.0`.
 *
 * @throws std::runtime_error naming everywhere it looked, since "CRUST1.0 is
 *         missing" is only actionable with that list
 */
std::string BundledCrust1();

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_DATA_PATH_HPP
