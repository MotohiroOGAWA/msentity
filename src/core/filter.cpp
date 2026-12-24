#include "msentity/core/filter.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

#include "msentity/core/ms_dataset.hpp"

namespace msentity {
namespace {

bool missing(const Value& value) {
  if (is_null(value)) return true;
  const auto* number = std::get_if<double>(&value);
  return number && std::isnan(*number);
}

bool number(const Value& value, double& out) {
  if (const auto* v = std::get_if<bool>(&value)) out = *v ? 1.0 : 0.0;
  else if (const auto* v = std::get_if<int64_t>(&value)) out = static_cast<double>(*v);
  else if (const auto* v = std::get_if<double>(&value)) out = *v;
  else if (const auto* v = std::get_if<std::string>(&value)) {
    std::size_t used = 0;
    try { out = std::stod(*v, &used); } catch (const std::exception&) { return false; }
    if (used != v->size()) return false;
  }
  else return false;
  return std::isfinite(out);
}

std::string text(const Value& value) {
  if (const auto* v = std::get_if<std::string>(&value)) return *v;
  if (const auto* v = std::get_if<bool>(&value)) return *v ? "true" : "false";
  if (const auto* v = std::get_if<int64_t>(&value)) return std::to_string(*v);
  if (const auto* v = std::get_if<double>(&value)) return std::to_string(*v);
  return "";
}

std::string folded(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value;
}

// Positions of a dataset view, ascending.
using Positions = std::vector<int64_t>;
using Warnings = std::vector<std::string>;

// Columns a neutral loss filter reads the precursor m/z from: the named one,
// or with "" every known precursor column of the view, in order of preference.
std::vector<std::string> precursor_columns(const MSDataset& dataset, const std::string& name) {
  if (!name.empty()) {
    if (!dataset.has_column(name)) throw KeyError("column not available in current view: " + name);
    return {name};
  }
  std::vector<std::string> found;
  for (const char* wanted : {"PrecursorMZ", "precursor_mz", "PEPMASS", "ParentMZ"}) {
    for (const auto& column : dataset.columns()) {
      if (folded(column) == folded(wanted) && std::find(found.begin(), found.end(), column) == found.end()) {
        found.push_back(column);
        break;
      }
    }
  }
  if (found.empty()) {
    throw KeyError("no precursor m/z column found (PrecursorMZ, precursor_mz, PEPMASS, or ParentMZ)");
  }
  return found;
}

// A positive precursor m/z. Text may hold more after the number (MGF "500.25 1200").
bool precursor_number(const Value& value, double& out) {
  const auto* v = std::get_if<std::string>(&value);
  if (!v) return number(value, out) && out > 0;
  const char* separators = " \t\r\n,";
  const auto begin = v->find_first_not_of(separators);
  if (begin == std::string::npos) return false;
  const auto end = v->find_first_of(separators, begin);
  return number(Value(v->substr(begin, end == std::string::npos ? end : end - begin)), out) && out > 0;
}

bool is_numeric(FilterOperator op) { return op >= FilterOperator::NumericEquals && op <= FilterOperator::LessEqual; }

// Errors in the filter itself, reported whichever rows its conditions are evaluated on.
void validate(const MSDataset& dataset, const FilterCondition& condition) {
  switch (condition.op) {
    case FilterOperator::Mask:
      if (condition.mask.size() != static_cast<std::size_t>(dataset.size())) {
        throw std::invalid_argument("filter mask length does not match dataset length");
      }
      return;
    case FilterOperator::RowIds:
      return;
    case FilterOperator::SpectrumPeak:
    case FilterOperator::NeutralLoss:
      if (!std::isfinite(condition.mz) || !std::isfinite(condition.tolerance) || condition.tolerance < 0 ||
          !std::isfinite(condition.minimum_relative_intensity) || condition.minimum_relative_intensity < 0 ||
          condition.minimum_relative_intensity > 1) {
        throw std::invalid_argument("invalid peak filter parameters");
      }
      if (condition.op == FilterOperator::NeutralLoss) precursor_columns(dataset, condition.precursor_column);
      return;
    case FilterOperator::TextEquals:
    case FilterOperator::TextNotEquals:
    case FilterOperator::Contains:
    case FilterOperator::NumericEquals:
    case FilterOperator::Greater:
    case FilterOperator::GreaterEqual:
    case FilterOperator::Less:
    case FilterOperator::LessEqual:
    case FilterOperator::IsMissing:
    case FilterOperator::IsNotMissing:
      if (condition.column.empty() || !dataset.has_column(condition.column)) {
        throw KeyError("column not available in current view: " + condition.column);
      }
      return;
  }
  throw std::invalid_argument("invalid filter operator");
}

void validate(const MSDataset& dataset, const FilterGroup& group) {
  if (group.logic != FilterLogic::And && group.logic != FilterLogic::Or) throw std::invalid_argument("invalid filter group logic");
  for (const auto& child : group.children) {
    std::visit([&](const auto& item) { validate(dataset, item); }, child);
  }
}

// Values of `column` at `rows` only.
std::vector<Value> values_at(const MSDataset& dataset, const std::string& column, const Positions& rows) {
  if (static_cast<int64_t>(rows.size()) == dataset.size()) return dataset.column_values(column);
  return dataset.select(rows).column_values(column);
}

void warn_skipped(Warnings* warnings, const std::string& filter, std::size_t skipped, std::size_t evaluated,
                  const std::string& reason) {
  if (!warnings || skipped == 0) return;
  warnings->push_back(filter + ": skipped " + std::to_string(skipped) + " of " + std::to_string(evaluated) +
                      " evaluated rows (" + reason + ")");
}

// The rows of `rows` with a matching peak (or neutral loss).
Positions matching_peaks(const MSDataset& dataset, const FilterCondition& condition, const Positions& rows,
                         Warnings* warnings) {
  const bool loss = condition.op == FilterOperator::NeutralLoss;
  std::vector<double> precursor;
  if (loss) {
    precursor.assign(rows.size(), std::nan(""));
    std::string names;
    for (const auto& column : precursor_columns(dataset, condition.precursor_column)) {
      names += (names.empty() ? "" : ", ") + column;
      auto values = values_at(dataset, column, rows);
      for (std::size_t k = 0; k < rows.size(); ++k) {
        double mz = 0;
        if (std::isnan(precursor[k]) && precursor_number(values[k], mz)) precursor[k] = mz;
      }
    }
    const auto skipped = std::count_if(precursor.begin(), precursor.end(), [](double mz) { return std::isnan(mz); });
    warn_skipped(warnings, "neutral loss filter", static_cast<std::size_t>(skipped), rows.size(),
                 "no positive numeric precursor m/z in " + names);
  }
  const double delta = condition.tolerance_ppm ? std::abs(condition.mz) * condition.tolerance / 1'000'000.0 : condition.tolerance;
  Positions result;
  for (std::size_t k = 0; k < rows.size(); ++k) {
    if (loss && std::isnan(precursor[k])) continue;
    auto spectrum = dataset.peaks().spectrum(rows[k]);
    double base = 0;
    for (int64_t p = 0; p < spectrum.size(); ++p) base = std::max(base, spectrum.intensity(p));
    for (int64_t p = 0; p < spectrum.size(); ++p) {
      double x = loss ? precursor[k] - spectrum.mz(p) : spectrum.mz(p);
      if (std::abs(x - condition.mz) <= delta &&
          (condition.minimum_relative_intensity == 0 || (base > 0 && spectrum.intensity(p) / base >= condition.minimum_relative_intensity))) {
        result.push_back(rows[k]);
        break;
      }
    }
  }
  return result;
}

bool compare(FilterOperator op, double a, double b) {
  switch (op) {
    case FilterOperator::NumericEquals: return a == b;
    case FilterOperator::Greater: return a > b;
    case FilterOperator::GreaterEqual: return a >= b;
    case FilterOperator::Less: return a < b;
    case FilterOperator::LessEqual: return a <= b;
    default: return false;
  }
}

// The rows of `rows` that match; no other row is looked at.
Positions matching(const MSDataset& dataset, const FilterCondition& condition, const Positions& rows, Warnings* warnings) {
  Positions result;
  if (rows.empty()) return result;
  if (condition.op == FilterOperator::Mask) {
    for (int64_t row : rows) if (condition.mask[static_cast<std::size_t>(row)]) result.push_back(row);
    return result;
  }
  if (condition.op == FilterOperator::RowIds) {
    std::unordered_set<int64_t> wanted(condition.row_ids.begin(), condition.row_ids.end());
    const auto& ids = dataset.peaks().index();
    for (int64_t row : rows) if (wanted.contains(ids[static_cast<std::size_t>(row)])) result.push_back(row);
    return result;
  }
  if (condition.op == FilterOperator::SpectrumPeak || condition.op == FilterOperator::NeutralLoss) {
    return matching_peaks(dataset, condition, rows, warnings);
  }
  const auto values = values_at(dataset, condition.column, rows);
  if (condition.op == FilterOperator::IsMissing || condition.op == FilterOperator::IsNotMissing) {
    for (std::size_t k = 0; k < rows.size(); ++k) {
      if (missing(values[k]) == (condition.op == FilterOperator::IsMissing)) result.push_back(rows[k]);
    }
    return result;
  }
  if (is_numeric(condition.op)) {
    double wanted = 0;
    if (!number(condition.value, wanted)) return result;
    std::size_t skipped = 0;
    for (std::size_t k = 0; k < rows.size(); ++k) {
      double value = 0;
      if (!number(values[k], value)) ++skipped;
      else if (compare(condition.op, value, wanted)) result.push_back(rows[k]);
    }
    warn_skipped(warnings, "numeric filter on " + condition.column, skipped, rows.size(), "missing or not a number");
    return result;
  }
  auto comparable = [&](const Value& value) { return condition.case_sensitive ? text(value) : folded(text(value)); };
  const std::string wanted = comparable(condition.value);
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const std::string value = comparable(values[k]);
    const bool match = condition.op == FilterOperator::TextEquals      ? value == wanted
                       : condition.op == FilterOperator::TextNotEquals ? value != wanted
                                                                       : value.find(wanted) != std::string::npos;
    if (match) result.push_back(rows[k]);
  }
  return result;
}

// AND: each child sees only the rows every earlier child accepted.
// OR: each child sees only the rows no earlier child accepted.
Positions matching(const MSDataset& dataset, const FilterGroup& group, const Positions& rows, Warnings* warnings) {
  const bool all = group.logic == FilterLogic::And;
  Positions open = rows;
  for (const auto& child : group.children) {
    if (open.empty()) break;
    auto matched = std::visit([&](const auto& item) { return matching(dataset, item, open, warnings); }, child);
    if (all) {
      open = std::move(matched);
    } else {
      Positions rest;
      std::set_difference(open.begin(), open.end(), matched.begin(), matched.end(), std::back_inserter(rest));
      open = std::move(rest);
    }
  }
  if (all) return open;
  Positions accepted;
  std::set_difference(rows.begin(), rows.end(), open.begin(), open.end(), std::back_inserter(accepted));
  return accepted;
}
}  // namespace

std::vector<bool> FilterEvaluator::evaluate(const MSDataset& dataset, const FilterGroup& group,
                                            std::vector<std::string>* warnings) {
  validate(dataset, group);
  Positions rows(static_cast<std::size_t>(dataset.size()));
  std::iota(rows.begin(), rows.end(), int64_t{0});
  std::vector<bool> mask(rows.size(), false);
  for (int64_t row : matching(dataset, group, rows, warnings)) mask[static_cast<std::size_t>(row)] = true;
  return mask;
}

MSDataset FilterEvaluator::filter(const MSDataset& dataset, const FilterGroup& group,
                                  std::vector<std::string>* warnings) {
  return dataset.filter(evaluate(dataset, group, warnings));
}

}  // namespace msentity
