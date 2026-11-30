// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigSchema.hpp
 * @brief The run YAML described as data: every section, key, type and rule
 *
 * ConfigSchema() is the one description of what a config may say. A key is one
 * row -- its name, its type, the values it takes, when it has to be there, when
 * it must not be, and what it is when left out -- and a new key is a new row:
 * the unknown-key check, the type check, the refusals and the default that
 * YamlConfig's getters read all come from it. What a row cannot say, because it
 * is about several keys at once, is a Rule on their section.
 *
 * A row is checked only where it is used (`Used`): a forward run may carry an
 * `inversion:` block whose values it never reads.
 */
#ifndef SEM_CONFIG_SCHEMA_HPP
#define SEM_CONFIG_SCHEMA_HPP

#include "common/Types.hpp"

#include <yaml-cpp/yaml.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace SEM {
namespace Schema {

/// `node[key]`, undefined when `node` is not a mapping or has no such key.
/// Never inserts, and never throws on a scalar, as operator[] does.
YAML::Node At(const YAML::Node& node, const std::string& key);

/// `node` as text, "" when it is not a scalar.
std::string Word(const YAML::Node& node);

/// What the checks know besides the section they are in.
struct Context {
    YAML::Node root;
    std::string file;      ///< the config's own path; a model file sits beside it
    bool run = true;       ///< a whole run, or only what a mesh is built from
    SimulationMode mode = SimulationMode::Forward;
    bool adjoint = false;  ///< the mode runs the adjoint
    int dim = 3;
    std::function<bool()> has_geo;  ///< whether the mesh's ellipticity is known
};

/// A section being checked: its node, its name in messages, and what holds it.
struct Place {
    const Context& ctx;
    YAML::Node node;
    std::string path;
    const Place* up = nullptr;

    YAML::Node operator[](const std::string& key) const { return At(node, key); }
    bool Has(const std::string& key) const { return At(node, key).IsDefined(); }
    /// A switch that is stated and true.
    bool On(const std::string& key) const;
    std::string Word(const std::string& key) const { return Schema::Word(At(node, key)); }
    bool Is(const std::string& key, const std::vector<std::string>& words) const;
    std::string Name(const std::string& key) const {
        return path.empty() ? key : path + "." + key;
    }
};

using Condition = std::function<bool(const Place&)>;
/// A check on a value, or on a whole section: what is wrong, or "".
using Check = std::function<std::string(const Place&, const YAML::Node& value,
                                        const std::string& name)>;

enum class Type {
    Bool, Int, Real, Text,
    Double,                      ///< a number held in double whatever real_t is
    Ints, Reals, Doubles, Texts, ///< lists of these
    Section,                     ///< a mapping with keys of its own
    Sections,                    ///< a list of mappings
    Any                          ///< left to its rules
};

/// One row: a key and everything that is asked of it.
class Key {
public:
    Key(std::string name, Type type, std::vector<Key> keys = {})
        : name_(std::move(name)), type_(type), keys_(std::move(keys)) {}

    /// What the getters read when the key is left out, as written in YAML; a
    /// list's is the empty list.
    Key& Default(const std::string& text = "") { fallback_ = text; has_fallback_ = true; return *this; }
    /// Must be there (where the condition holds); `why` ends the message.
    Key& Needed(Condition when = nullptr, const std::string& why = "");
    /// Must not be there where the condition holds; `why` is the message.
    Key& Refused(Condition when, const std::string& why);
    /// Said, where the condition holds, to be there and not read: a key that
    /// does no harm and that nobody should count on. It is checked all the same.
    Key& Unread(Condition when, const std::string& why);
    /// Not looked at unless the condition holds.
    Key& Used(Condition when) { used_ = std::move(when); return *this; }
    /// One of these, each entry of a list.
    Key& In(std::vector<std::string> words) { words_ = std::move(words); return *this; }
    /// The key's old name: still read, with a warning.
    Key& Was(const std::string& name) { old_name_ = name; return *this; }
    /// A null value is as good as none.
    Key& NullIsAbsent() { null_is_absent_ = true; return *this; }

    Key& Positive() { return Range([](double v) { return v > 0.0; }, "must be positive"); }
    Key& AtLeast(int n);
    Key& NonNegative() { return Range([](double v) { return v >= 0.0; }, "must be >= 0"); }
    /// A number (each entry of a list) `ok` holds for; `must` says what it is.
    Key& Range(std::function<bool(double)> ok, const std::string& must);
    Key& NonEmpty();       ///< a list with entries, or a text that is not ""
    Key& PerDimension();   ///< a list of simulation.dimension entries
    Key& Rule(Check check) { checks_.push_back(std::move(check)); return *this; }

    const std::string& Name() const { return name_; }
    const std::vector<Key>& Keys() const { return keys_; }
    std::vector<Key>& Keys() { return keys_; }
    bool HasDefault() const { return has_fallback_; }
    /// The default as a node; a list's default is the empty one.
    YAML::Node DefaultNode() const;
    bool IsAbsent(const YAML::Node& value) const {
        return !value.IsDefined() || (null_is_absent_ && value.IsNull());
    }

    /// Move a value stated under the old name to this one, and say so; then
    /// the same below it.
    void AdoptOldNames(const Place& place) const;

    /// Refuse (std::invalid_argument) what this row does not take.
    void CheckIn(const Place& place) const;

private:
    void AdoptOldName(const Place& place) const;
    void CheckType(const YAML::Node& value, const std::string& name) const;

    std::string name_;
    std::string old_name_;
    Type type_;
    std::vector<Key> keys_;
    std::string fallback_;
    bool has_fallback_ = false;
    bool null_is_absent_ = false;
    std::vector<std::pair<Condition, std::string>> needed_, refused_, unread_;
    Condition used_;
    std::vector<std::string> words_;
    std::vector<Check> checks_;
};

/// The row of `name` in `keys`, or null.
const Key* Find(const std::vector<Key>& keys, const std::string& name);

/// Check `place` against `keys`: a key none of them names is refused, then
/// each in turn.
void CheckKeys(const std::vector<Key>& keys, const Place& place);

}  // namespace Schema

// ---- What both the checks and YamlConfig's getters ask -------------------------

/// The name of `receivers.list[i]`: its own, or "R<i>" when it gives none.
std::string ListReceiverName(const YAML::Node& rec, size_t i);

/// The name `receivers.line` gives its point i (from 0): R001, R002, ...
std::string LineReceiverName(int i);

/// The element attributes one side of a coupled material claims, from either
/// `attribute: N` or `attributes: [N, ...]`.
std::vector<int> ReadDomainAttributes(const YAML::Node& side);

/// Why a medium of this material.type cannot carry a source of this kind, and
/// what to write instead; "" when it can. A coupled medium carries every kind,
/// each on the side KindInfo::fluid names. For the config's own list and for a
/// bundle's sources alike.
std::string SourceKindRefusal(const std::string& kind, const std::string& material_type);

/// A path written in the run YAML, taken from the directory that YAML sits in
/// rather than from the working directory. An absolute path is left alone, and
/// so is a config with no directory in its name.
///
/// Only `format: geographic_grid` resolves this way; `format: grid` takes its
/// `file` as written and always has, so changing it would move every config
/// that relies on it. The divergence is deliberate: the mixed-attribute YAML
/// has always resolved its entries against itself, and the alternative is that
/// `cd` decides which Earth a config means.
std::string ResolveBesideConfig(const std::string& path, const std::string& config_path);

/// Whether MPI is up: a tool or a test may read a config without it.
bool MpiRunning();

/// Whether this process prints the config's warnings: rank 0, or the only
/// process when MPI is not running (a tool or a test reading a config).
bool IsRootRank();

/// The whole config, top-level sections first.
const std::vector<Schema::Key>& ConfigSchema();

/// Check a loaded config; throws std::invalid_argument with the first refusal.
void CheckConfig(const Schema::Context& context);

}  // namespace SEM

#endif  // SEM_CONFIG_SCHEMA_HPP
