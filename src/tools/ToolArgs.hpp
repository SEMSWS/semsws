// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ToolArgs.hpp
 * @brief The one command-line parser the tools in src/tools share
 *
 * An option is declared once, with the variable it fills, and Parse()
 * refuses anything else: an unknown option, an option missing its value, a
 * number with anything left over after it, and a non-finite one. The message
 * names the option. A trailing option without a value is an error too.
 *
 * The conventions every tool follows through this parser:
 *   - options are `--kebab-case`; a single-dash spelling survives only as an
 *     alias where a driver still passes it;
 *   - `-h` / `--help` prints the usage on stdout and exits 0;
 *   - a usage error prints the reason, then the usage, on stderr and exits 1,
 *     as does any other failure;
 *   - a scalar result is written as `NAME=value` lines (WriteScalars), with
 *     enough digits to read back the same double.
 *
 * Output goes from rank 0 only, so the tools stay quiet under mpirun.
 */
#ifndef SEM_TOOLS_TOOLARGS_HPP
#define SEM_TOOLS_TOOLARGS_HPP

#include <mpi.h>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace SEM {

class ToolArgs {
public:
    ToolArgs(const char* tool, int argc, char** argv)
        : tool_(tool), argc_(argc), argv_(argv) {}

    /// The usage text printed by --help and after a usage error.
    void Usage(std::string text) { usage_ = std::move(text); }

    /// An option taking a value. The first name is the one messages use.
    void Add(std::initializer_list<const char*> names, std::string& out) {
        Declare(names, Kind::String, &out);
    }
    void Add(std::initializer_list<const char*> names, double& out) {
        Declare(names, Kind::Double, &out);
    }
    void Add(std::initializer_list<const char*> names, float& out) {
        Declare(names, Kind::Float, &out);
    }
    void Add(std::initializer_list<const char*> names, int& out) {
        Declare(names, Kind::Int, &out);
    }
    /// A list of integers, e.g. `--freeze-attr 1,2` or `"1 2"`.
    void Add(std::initializer_list<const char*> names, std::vector<int>& out) {
        Declare(names, Kind::IntList, &out);
    }
    /// A list of numbers, e.g. `--origin 0,0,-800` or `-z "0 400 41"`.
    void Add(std::initializer_list<const char*> names, std::vector<double>& out) {
        Declare(names, Kind::DoubleList, &out);
    }
    /// An option that may be repeated; each value is appended.
    void Repeat(std::initializer_list<const char*> names,
                std::vector<std::string>& out) {
        Declare(names, Kind::Repeated, &out);
    }
    /// An option without a value: sets `out` to `value` when given.
    void Flag(std::initializer_list<const char*> names, bool& out,
              bool value = true) {
        Declare(names, value ? Kind::FlagOn : Kind::FlagOff, &out);
    }
    /// Arguments that are not options, in order. Without this they are refused.
    void Positional(std::vector<std::string>& out) { positional_ = &out; }

    /// True when the tool should run. False after --help (ExitCode 0) or a
    /// usage error (ExitCode 1), with what was wrong already printed.
    bool Parse() {
        for (int i = 1; i < argc_; i++) {
            const std::string arg = argv_[i];
            if (arg == "-h" || arg == "--help") {
                if (Root()) { std::cout << usage_; }
                exit_code_ = 0;
                return false;
            }
            Option* opt = Find(arg);
            if (!opt) {
                if (positional_ && !LooksLikeOption(arg)) {
                    positional_->push_back(arg);
                    continue;
                }
                return Refuse("unknown option '" + arg + "'");
            }
            opt->given = true;
            if (opt->kind == Kind::FlagOn || opt->kind == Kind::FlagOff) {
                *static_cast<bool*>(opt->out) = (opt->kind == Kind::FlagOn);
                continue;
            }
            if (i + 1 >= argc_) {
                return Refuse(opt->names.front() + " needs a value");
            }
            if (!Store(*opt, argv_[++i])) { return false; }
        }
        return true;
    }

    /// Whether any of the option's spellings was on the command line.
    bool Given(const char* name) const {
        for (const Option& o : options_) {
            for (const std::string& n : o.names) {
                if (n == name) { return o.given; }
            }
        }
        return false;
    }

    /// Prints "tool: why", then the usage, on stderr, and returns the exit
    /// code for it (1): `return args.Fail("...");` from main.
    int Fail(const std::string& why) {
        if (Root()) {
            std::cerr << tool_ << ": " << why << "\n";
            if (!usage_.empty()) { std::cerr << usage_; }
        }
        exit_code_ = 1;
        return exit_code_;
    }

    int ExitCode() const { return exit_code_; }

    /// Rank 0, or the only process when MPI was never initialised.
    static bool Root() {
        int init = 0;
        MPI_Initialized(&init);
        if (!init) { return true; }
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank == 0;
    }

    /// Strict conversions, for a value a tool takes apart itself: the whole
    /// string must be the number, and a double must be finite.
    static bool ToDouble(const std::string& s, double& v) {
        if (s.empty()) { return false; }
        char* end = nullptr;
        errno = 0;
        v = std::strtod(s.c_str(), &end);
        return end == s.c_str() + s.size() && errno != ERANGE &&
               std::isfinite(v);
    }

    static bool ToInt(const std::string& s, int& v) {
        if (s.empty()) { return false; }
        char* end = nullptr;
        errno = 0;
        const long l = std::strtol(s.c_str(), &end, 10);
        if (end != s.c_str() + s.size() || errno == ERANGE ||
            l < std::numeric_limits<int>::min() ||
            l > std::numeric_limits<int>::max()) {
            return false;
        }
        v = static_cast<int>(l);
        return true;
    }

private:
    enum class Kind { String, Double, Float, Int, IntList, DoubleList,
                      Repeated, FlagOn, FlagOff };
    struct Option {
        std::vector<std::string> names;
        Kind kind;
        void* out;
        bool given = false;
    };

    bool Refuse(const std::string& why) {
        Fail(why);
        return false;
    }

    void Declare(std::initializer_list<const char*> names, Kind kind,
                 void* out) {
        Option o{{}, kind, out};
        for (const char* n : names) { o.names.emplace_back(n); }
        options_.push_back(std::move(o));
    }

    Option* Find(const std::string& arg) {
        for (Option& o : options_) {
            for (const std::string& n : o.names) {
                if (n == arg) { return &o; }
            }
        }
        return nullptr;
    }

    /// "-x" or "--x", but not a negative number such as "-3".
    static bool LooksLikeOption(const std::string& a) {
        return a.size() > 1 && a[0] == '-' &&
               !(std::isdigit(static_cast<unsigned char>(a[1])) || a[1] == '.');
    }

    /// A list separated by commas, blanks, or both: `1,2`, `"1 2"` and
    /// `"1, 2"` are one list. MFEM's parser read a list by blanks and stopped
    /// at the first comma, keeping what came before it in silence, so both
    /// spellings are in use. A field empty between two commas is kept, so
    /// that it is refused rather than skipped.
    static std::vector<std::string> Split(const std::string& s) {
        std::vector<std::string> out;
        std::string::size_type pos = 0;
        while (true) {
            const auto comma = s.find(',', pos);
            std::istringstream field(s.substr(
                pos, comma == std::string::npos ? std::string::npos
                                                : comma - pos));
            std::string token;
            bool any = false;
            while (field >> token) { out.push_back(token); any = true; }
            if (!any) { out.push_back(std::string()); }
            if (comma == std::string::npos) { break; }
            pos = comma + 1;
        }
        return out;
    }

    bool Store(Option& o, const std::string& value) {
        const std::string& name = o.names.front();
        switch (o.kind) {
        case Kind::String:
            *static_cast<std::string*>(o.out) = value;
            return true;
        case Kind::Repeated:
            static_cast<std::vector<std::string>*>(o.out)->push_back(value);
            return true;
        case Kind::Double:
        case Kind::Float: {
            double v = 0.0;
            if (!ToDouble(value, v)) {
                return Refuse(name + " expects a finite number, got '" + value + "'");
            }
            if (o.kind == Kind::Double) { *static_cast<double*>(o.out) = v; }
            else { *static_cast<float*>(o.out) = static_cast<float>(v); }
            return true;
        }
        case Kind::Int:
            if (!ToInt(value, *static_cast<int*>(o.out))) {
                return Refuse(name + " expects an integer, got '" + value + "'");
            }
            return true;
        case Kind::IntList: {
            auto& list = *static_cast<std::vector<int>*>(o.out);
            list.clear();
            for (const std::string& t : Split(value)) {
                int v = 0;
                if (!ToInt(t, v)) {
                    return Refuse(name + " expects a list of integers, got '"
                                + value + "'");
                }
                list.push_back(v);
            }
            return true;
        }
        case Kind::DoubleList: {
            auto& list = *static_cast<std::vector<double>*>(o.out);
            list.clear();
            for (const std::string& t : Split(value)) {
                double v = 0.0;
                if (!ToDouble(t, v)) {
                    return Refuse(name + " expects a list of numbers, got '"
                                + value + "'");
                }
                list.push_back(v);
            }
            return true;
        }
        case Kind::FlagOn:
        case Kind::FlagOff:
            break;
        }
        return true;
    }

    std::string tool_;
    int argc_;
    char** argv_;
    std::string usage_;
    std::vector<Option> options_;
    std::vector<std::string>* positional_ = nullptr;
    int exit_code_ = 0;
};

/// A tool's scalar results as `NAME=value` lines in `path`, from rank 0, with
/// enough digits (17) to read back the same double. False when the file
/// cannot be written; the caller reports it.
inline bool WriteScalars(
    const std::string& path,
    std::initializer_list<std::pair<const char*, double>> values) {
    if (!ToolArgs::Root()) { return true; }
    std::ofstream ofs(path);
    if (!ofs) { return false; }
    ofs << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& v : values) { ofs << v.first << "=" << v.second << "\n"; }
    return static_cast<bool>(ofs);
}

}  // namespace SEM

#endif  // SEM_TOOLS_TOOLARGS_HPP
