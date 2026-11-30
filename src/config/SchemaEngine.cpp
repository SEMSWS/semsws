// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SchemaEngine.cpp
 * @brief How a row of ConfigSchema() is checked against a config
 */

#include "config/ConfigSchema.hpp"
#include "config/ConfigError.hpp"
#include "config/YamlKeys.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <iostream>
#include <set>
#include <sstream>

namespace SEM {
namespace Schema {

using mfem::real_t;

namespace {

/// The value as written and where, for the end of a message.
std::string Got(const YAML::Node& value) {
    YAML::Emitter flow;
    flow.SetSeqFormat(YAML::Flow);
    flow.SetMapFormat(YAML::Flow);
    flow << value;
    std::string text = flow.c_str();
    if (text.size() > 60) { text = text.substr(0, 57) + "..."; }
    std::ostringstream oss;
    oss << " (got " << text;
    if (value.Mark().line >= 0) { oss << ", line " << value.Mark().line + 1; }
    oss << ")";
    return oss.str();
}

template <typename T>
bool Reads(const YAML::Node& value) {
    try {
        (void)value.as<T>();
        return true;
    } catch (const YAML::Exception&) {
        return false;
    }
}

struct TypeWords {
    bool (*reads)(const YAML::Node&);
    const char* what;
};

TypeWords WordsOf(Type type) {
    switch (type) {
        case Type::Bool:    return {&Reads<bool>, "true or false"};
        case Type::Int:     return {&Reads<int>, "a whole number"};
        case Type::Real:    return {&Reads<real_t>, "a number"};
        case Type::Double:  return {&Reads<double>, "a number"};
        case Type::Text:    return {&Reads<std::string>, "a text"};
        case Type::Ints:    return {&Reads<std::vector<int>>, "a list of whole numbers"};
        case Type::Reals:   return {&Reads<std::vector<real_t>>, "a list of numbers"};
        case Type::Doubles: return {&Reads<std::vector<double>>, "a list of numbers"};
        case Type::Texts:   return {&Reads<std::vector<std::string>>, "a list of texts"};
        // An empty one -- null, `{}` or `[]` -- states nothing and is no mistake.
        case Type::Section:
            return {[](const YAML::Node& v) {
                        return v.IsMap() || v.IsNull() || (v.IsSequence() && v.size() == 0);
                    }, "a mapping"};
        case Type::Sections:
            return {[](const YAML::Node& v) { return v.IsSequence() || v.IsNull(); },
                    "a list"};
        case Type::Any: break;
    }
    return {[](const YAML::Node&) { return true; }, ""};
}

/// `value`, or each of its entries when it is a list.
template <typename Visit>
void ForEachEntry(const YAML::Node& value, Visit visit) {
    if (!value.IsSequence()) { visit(value); return; }
    for (const auto& entry : value) { visit(entry); }
}

std::string Listed(const std::vector<std::string>& words) {
    std::string out;
    for (size_t i = 0; i < words.size(); i++) {
        out += (i == 0 ? "" : i + 1 == words.size() ? " or " : ", ") + ("'" + words[i] + "'");
    }
    return out;
}

}  // namespace

YAML::Node At(const YAML::Node& node, const std::string& key) {
    if (node.IsDefined() && node.IsMap()) {
        const YAML::Node value = node[key];
        if (value.IsDefined()) { return value; }
    }
    // Not the invalid node operator[] returns for a missing key, on which
    // every question but IsDefined throws.
    return YAML::Node(YAML::NodeType::Undefined);
}

std::string Word(const YAML::Node& node) {
    return node.IsDefined() && node.IsScalar() ? node.as<std::string>() : std::string();
}

bool Place::On(const std::string& key) const {
    const YAML::Node value = At(node, key);
    return value.IsDefined() && value.as<bool>(false);
}

bool Place::Is(const std::string& key, const std::vector<std::string>& words) const {
    return std::find(words.begin(), words.end(), Word(key)) != words.end();
}

Key& Key::Needed(Condition when, const std::string& why) {
    needed_.emplace_back(std::move(when), why);
    return *this;
}

Key& Key::Refused(Condition when, const std::string& why) {
    refused_.emplace_back(std::move(when), why);
    return *this;
}

Key& Key::Unread(Condition when, const std::string& why) {
    unread_.emplace_back(std::move(when), why);
    return *this;
}

Key& Key::AtLeast(int n) {
    return Range([n](double v) { return v >= n; },
                 (type_ == Type::Int ? "must be a whole number of at least "
                                     : "must be at least ") + std::to_string(n));
}

Key& Key::Range(std::function<bool(double)> ok, const std::string& must) {
    return Rule([ok, must](const Place&, const YAML::Node& value, const std::string& name) {
        std::string why;
        ForEachEntry(value, [&](const YAML::Node& v) {
            if (why.empty() && !ok(v.as<double>())) { why = name + " " + must + Got(v); }
        });
        return why;
    });
}

Key& Key::NonEmpty() {
    return Rule([](const Place&, const YAML::Node& value, const std::string& name) {
        const bool empty = value.IsSequence() ? value.size() == 0 : Schema::Word(value).empty();
        return empty ? name + " is empty" : std::string();
    });
}

Key& Key::PerDimension() {
    return Rule([](const Place& at, const YAML::Node& value, const std::string& name) {
        return static_cast<int>(value.size()) == at.ctx.dim ? std::string()
            : name + " must have length equal to simulation.dimension ("
              + std::to_string(at.ctx.dim) + ")" + Got(value);
    });
}

void Key::AdoptOldNames(const Place& place) const {
    if (!old_name_.empty() && place.Has(old_name_)) { AdoptOldName(place); }
    const YAML::Node value = place[name_];
    for (const Key& k : keys_) {
        if (type_ == Type::Section) {
            k.AdoptOldNames(Place{place.ctx, value, place.Name(name_), &place});
        }
        for (size_t i = 0; type_ == Type::Sections && value.IsSequence() && i < value.size(); i++) {
            k.AdoptOldNames(Place{place.ctx, value[i],
                                  place.Name(name_) + "[" + std::to_string(i) + "]", &place});
        }
    }
}

void Key::AdoptOldName(const Place& place) const {
    const std::string old_name = place.Name(old_name_), name = place.Name(name_);
    SEM_CONFIG_REQUIRE(!place.Has(name_), old_name << " is the old name of " << name
                                          << " and both are given; keep " << name);
    if (IsRootRank()) {
        std::cerr << "WARNING: " << old_name << " is now " << name
                  << "; the old name is still read\n";
    }
    YAML::Node section = place.node;   // the config's own, not a copy
    section[name_] = place[old_name_];
    section.remove(old_name_);
}

YAML::Node Key::DefaultNode() const {
    const bool list = type_ == Type::Ints || type_ == Type::Reals || type_ == Type::Doubles
                   || type_ == Type::Texts;
    return list ? YAML::Node(YAML::NodeType::Sequence) : YAML::Node(fallback_);
}

void Key::CheckIn(const Place& place) const {
    const YAML::Node value = place[name_];
    const std::string name = place.Name(name_);
    for (const auto& [when, why] : unread_) {
        if (IsAbsent(value) || !when(place)) { continue; }
        if (IsRootRank()) { std::cerr << "WARNING: " << name << " is not read: " << why << "\n"; }
        break;
    }
    if (used_ && !used_(place)) { return; }

    if (IsAbsent(value)) {
        for (const auto& [when, why] : needed_) {
            if (when && !when(place)) { continue; }
            SEM_CONFIG_REFUSE("Missing required "
                << (type_ == Type::Section ? "section: " : "parameter: ") << name
                << (why.empty() ? "" : " (" + why + ")"));
        }
        return;
    }
    for (const auto& [when, why] : refused_) {
        SEM_CONFIG_REQUIRE(when && !when(place), name << ": " << why);
    }

    CheckType(value, name);
    if (!words_.empty()) {
        ForEachEntry(value, [&](const YAML::Node& v) {
            SEM_CONFIG_REQUIRE(
                std::find(words_.begin(), words_.end(), v.as<std::string>()) != words_.end(),
                "Invalid " << name << ": must be " << Listed(words_) << Got(v));
        });
    }
    if (type_ == Type::Section) {
        CheckKeys(keys_, Place{place.ctx, value, name, &place});
    } else if (type_ == Type::Sections) {
        for (size_t i = 0; i < value.size(); i++) {
            const Place entry{place.ctx, value[i], name + "[" + std::to_string(i) + "]", &place};
            SEM_CONFIG_REQUIRE(entry.node.IsMap() || entry.node.IsNull(),
                               entry.path << " must be a mapping" << Got(entry.node));
            CheckKeys(keys_, entry);
        }
    }
    for (const Check& check : checks_) {
        const std::string why = check(place, value, name);
        SEM_CONFIG_REQUIRE(why.empty(), why);
    }
}

void Key::CheckType(const YAML::Node& value, const std::string& name) const {
    const TypeWords words = WordsOf(type_);
    SEM_CONFIG_REQUIRE(words.reads(value), name << " must be " << words.what << Got(value));
}

const Key* Find(const std::vector<Key>& keys, const std::string& name) {
    const auto it = std::find_if(keys.begin(), keys.end(),
                                 [&](const Key& k) { return k.Name() == name; });
    return it == keys.end() ? nullptr : &*it;
}

void CheckKeys(const std::vector<Key>& keys, const Place& place) {
    std::set<std::string> known;
    for (const Key& k : keys) { known.insert(k.Name()); }
    std::string why;
    // The drivers put blocks of their own beside the sections (`run:`), so
    // the root's unknown keys are warned about, in CheckConfig.
    SEM_CONFIG_REQUIRE(place.path.empty()
                       || CheckKnownKeys(place.node, known, place.path, why), why);
    for (const Key& k : keys) { k.CheckIn(place); }
}

}  // namespace Schema
}  // namespace SEM
