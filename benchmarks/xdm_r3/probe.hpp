#pragma once

#include <gguf.h>
#include <llama.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sys/resource.h>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using Row = std::vector<float>;

static void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

// Check tensor extents and count real storage types, not just the filename/file_type.
static json inspect(const char * path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    auto * g = file.get();
    require(g != nullptr, "invalid GGUF");
    const auto bytes = std::filesystem::file_size(path);
    const size_t start = gguf_get_data_offset(g);
    require(bytes >= start, "short GGUF header");
    std::map<std::string, int> types;
    std::map<std::string, uint64_t> storage;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const size_t offset = gguf_get_tensor_offset(g, i);
        require(offset <= bytes - start && gguf_get_tensor_size(g, i) <= bytes - start - offset,
                "truncated GGUF tensor");
        const auto * type = ggml_type_name(gguf_get_tensor_type(g, i));
        ++types[type];
        storage[type] += gguf_get_tensor_size(g, i);
    }
    const auto key = gguf_find_key(g, "general.file_type");
    json info = {{"bytes", bytes}, {"tensors", types}, {"tensor_bytes", storage}};
    const auto arch = gguf_find_key(g, "general.architecture");
    if (arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING) {
        info["architecture"] = gguf_get_val_str(g, arch);
    }
    if (key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_UINT32) {
        info["file_type"] = gguf_get_val_u32(g, key);
    }
    return info;
}

static Row checked(const float * data, int size) {
    require(data && size > 0, "missing output");
    Row row(data, data + size);
    require(std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }), "nonfinite output");
    const auto bounds = std::minmax_element(row.begin(), row.end());
    require(*bounds.first < *bounds.second, "constant output");
    return row;
}

static double max_delta(const Row & a, const Row & b) {
    require(a.size() == b.size(), "output size changed");
    double delta = 0;
    for (size_t i = 0; i < a.size(); ++i) delta = std::max(delta, std::abs(double(a[i]) - b[i]));
    return delta;
}
