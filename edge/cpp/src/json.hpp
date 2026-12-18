// A small JSON reader for the package manifest, and helpers for writing JSON lines.
// It implements RFC 8259 (objects, arrays, strings with escapes, numbers, literals) with a
// nesting limit; duplicate object keys are rejected.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gutteil {

class JsonError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };
  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;

  Json() = default;
  static Json parse(const std::string& text);

  Type type() const noexcept { return type_; }
  bool is_null() const noexcept { return type_ == Type::Null; }
  bool is_number() const noexcept { return type_ == Type::Number; }
  bool is_string() const noexcept { return type_ == Type::String; }
  bool is_array() const noexcept { return type_ == Type::Array; }
  bool is_object() const noexcept { return type_ == Type::Object; }

  // Typed accessors; each throws JsonError when the value has another type.
  bool as_bool() const;
  double as_number() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  // Object member lookup: find() returns nullptr when absent, at() throws.
  const Json* find(const std::string& key) const;
  const Json& at(const std::string& key) const;

 private:
  friend class JsonParser;
  Type type_ = Type::Null;
  bool bool_ = false;
  double number_ = 0.0;
  std::string string_;
  Array array_;
  Object object_;
};

// JSON string literal for ``s`` (quotes included), escaping control characters.
std::string json_quote(const std::string& s);

// Shortest decimal representation that reads back to exactly ``v`` (JSON has no NaN/inf:
// those become null).
std::string json_number(double v);

}  // namespace gutteil
