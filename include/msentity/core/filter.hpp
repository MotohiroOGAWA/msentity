#pragma once

#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "msentity/value.hpp"

namespace msentity {

class MSDataset;

enum class FilterLogic { And, Or };

enum class FilterOperator {
  TextEquals,
  TextNotEquals,
  Contains,
  NumericEquals,
  Greater,
  GreaterEqual,
  Less,
  LessEqual,
  IsMissing,
  IsNotMissing,
  SpectrumPeak,
  NeutralLoss,
  Mask,
  RowIds,
};

struct FilterCondition {
  FilterOperator op = FilterOperator::TextEquals;
  std::string column;
  Value value{};
  bool case_sensitive = false;
  double mz = 0.0;
  double tolerance = 0.0;
  bool tolerance_ppm = false;
  double minimum_relative_intensity = 0.0;
  // NeutralLoss: column of the precursor m/z; "" detects it (PrecursorMZ,
  // precursor_mz, PEPMASS, ParentMZ; case-insensitive).
  std::string precursor_column = "PrecursorMZ";
  std::vector<bool> mask;
  std::vector<int64_t> row_ids;
};

struct FilterGroup;
using FilterNode = std::variant<FilterCondition, FilterGroup>;

struct FilterGroup {
  FilterLogic logic = FilterLogic::And;
  std::vector<FilterNode> children;
};

class FilterEvaluator {
 public:
  // Children are evaluated in order, on the rows still undecided only: an AND
  // group passes on the rows that matched so far, an OR group those that did
  // not. Put cheap or selective conditions first. Unknown columns and invalid
  // parameters throw whichever rows are left.
  //
  // Rows whose value is needed as a number but is missing or not numeric never
  // match (numeric comparisons, the precursor m/z of NeutralLoss). `warnings`,
  // when given, receives one message per condition that skipped such rows.
  static std::vector<bool> evaluate(const MSDataset& dataset, const FilterGroup& group,
                                    std::vector<std::string>* warnings = nullptr);
  static MSDataset filter(const MSDataset& dataset, const FilterGroup& group,
                          std::vector<std::string>* warnings = nullptr);
};

}  // namespace msentity
