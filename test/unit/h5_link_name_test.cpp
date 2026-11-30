// SPDX-License-Identifier: GPL-3.0-or-later
// H5LinkName reads a link name of any length. The readers used a 256-byte
// buffer and built the name from the length H5Lget_name_by_idx returns, which
// is the full length whatever the buffer, so a receiver group named with 256
// characters or more was read past the end of the buffer.

#include "config/H5Util.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

#include "Require.hpp"

int main() {
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + "/h5_link_name_"
                           + std::to_string(::getpid()) + ".h5";
    const std::string longname(300, 'r');
    {
        SEM::H5Id f(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT),
                    SEM::H5Id::File);
        SEM::H5Id a(H5Gcreate2(f, "R0001", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                    SEM::H5Id::Group);
        SEM::H5Id b(H5Gcreate2(f, longname.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT),
                    SEM::H5Id::Group);
    }
    SEM::H5Id f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), SEM::H5Id::File);
    // Name order: "R0001" before "rrr..." (ASCII 'R' < 'r').
    REQUIRE(SEM::H5LinkName(f, 0) == "R0001");
    REQUIRE(SEM::H5LinkName(f, 1) == longname);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);   // index 2 does not exist
    REQUIRE(SEM::H5LinkName(f, 2).empty());
    std::remove(path.c_str());
    std::printf("h5_link_name: ok\n");
    return 0;
}
