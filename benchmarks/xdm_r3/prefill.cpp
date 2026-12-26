// XDM-R3: native llama.cpp audit and synthetic benchmark, no sampling or state files.
#include "../xdm_r3d/observe.hpp"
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

static json prefill(const char * path, const std::string & arch, const std::string & mode) {
    const bool scan = mode == "scan";
    const bool extract = mode == "extract" || scan;
    const bool observe = mode == "observe";
    BoundaryTrace trace;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(path, mp), llama_model_free);
    auto * m = model.get();
    require(m != nullptr, "model load failed");
    char actual[64] = {};
    require(llama_model_meta_val_str(m, "general.architecture", actual, sizeof(actual)) > 0 && arch == actual,
            "unexpected architecture");
    const auto * vocab = llama_model_get_vocab(m);
    const int layers = llama_model_n_layer(m), width = llama_model_n_embd(m);
    const int output = llama_model_n_embd_out(m), logits = llama_vocab_n_tokens(vocab);
    require(layers >= 4 && width > 0 && output > 0 && logits > 0, "invalid model shape");
    require(!observe || (arch == "qwen4exp" && layers == 40 && width == 2048), "unexpected trace model");
    const int tap = observe ? 16 : layers / 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = extract ? 16 : 4;
    if (observe) {
        cp.cb_eval = BoundaryTrace::observe;
        cp.cb_eval_user_data = &trace;
    }
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.offload_kqv = cp.op_offload = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(m, cp), llama_free);
    auto * ctx = context.get();
    require(ctx != nullptr, "context failed");
    json texts;
    std::vector<int> taps{tap};
    if (extract) {
        texts = json::parse(std::cin);
        if (scan) {
            taps = texts.at("layers").get<std::vector<int>>();
            const bool frozen_pair = arch == "qwen4exp" && taps == std::vector<int>{16, 20};
            require((taps.size() == 9 || frozen_pair) && std::find(taps.begin(), taps.end(), tap) != taps.end(),
                    "invalid scan");
            auto inputs = std::move(texts.at("texts"));
            texts = std::move(inputs);
        }
        require(texts.is_array() && !texts.empty() && texts.size() <= 241, "unexpected corpus size");
    }
    int previous = 0;
    for (int lid : taps) {
        require(lid > previous && lid < layers, "invalid layer order or index");
        llama_set_embeddings_layer_inp(ctx, lid, true);
        previous = lid;
    }
    auto mem = llama_get_memory(ctx);
    require(mem != nullptr, "no sequence memory");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch != nullptr, "batch allocation failed");
    llama_token ids[64];
    auto tokenize = [&](const std::string & text) {
        require(!text.empty() && text.size() <= 1024, "invalid text size");
        const int n = llama_tokenize(vocab, text.data(), text.size(), ids, 64, true, false);
        require(n > 0 && n <= 64, "unexpected token count");
        return n;
    };
    using Clock = std::chrono::steady_clock;
    struct Outputs { Row last, middle, scores; std::map<std::string, Row> extra; double read_us; };
    auto run = [&](int begin, int end) {
        llama_batch_ext_clear(batch.get());
        for (int i = begin; i < end; ++i) {
            const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            const llama_pos pos = i;
            require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &pos) &&
                    llama_batch_ext_set_output_embd(batch.get(), idx, true), "batch setup failed");
        }
        // DECODE is llama.cpp's decoder-only forward pass, not an autoregressive loop.
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem, 0) == end - 1, "sequence position mismatch");
        const auto start = Clock::now();
        Outputs result{};
        result.last = checked(llama_get_embeddings_ith(ctx, -1), output);
        for (int lid : taps) {
            const float * data = llama_get_embeddings_layer_inp(ctx, lid);
            require(data != nullptr, "missing layer input");
            auto row = checked(data + (end - begin - 1) * width, width);
            if (lid == tap) result.middle = std::move(row);
            else result.extra.emplace("layer_" + std::to_string(lid), std::move(row));
        }
        result.read_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (!extract) result.scores = checked(llama_get_logits_ith(ctx, -1), logits);
        return result;
    };
    if (extract) {
        // One fresh sequence per question. Do not serialize logits or sequence memory.
        json rows = json::array();
        for (const auto & text : texts) {
            const auto start = Clock::now();
            llama_memory_clear(mem, true);
            require(llama_memory_seq_pos_max(mem, 0) == -1, "stale sequence");
            const int n = tokenize(text.get_ref<const std::string &>());
            const auto result = run(0, n);
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            rows.push_back({{"tokens", n}, {"ms", ms}, {"middle", result.middle}, {"final", result.last}});
            if (scan) {
                rows.back()["read_us"] = result.read_us;
                for (const auto & item : result.extra) rows.back()[item.first] = item.second;
            }
            if (rows.size() % 12 == 0) std::cerr << "extracted " << rows.size() << '/' << texts.size() << '\n';
        }
        rusage usage{};
        require(getrusage(RUSAGE_SELF, &usage) == 0, "no RSS measurement");
        return {{"tap_index", tap}, {"peak_rss_kib", usage.ru_maxrss}, {"rows", std::move(rows)}};
    }
    const int n = tokenize("小舒，三排椅子，每排四把，一共几把？");
    require(n >= 4, "short audit prompt");
    if (observe) {
        trace.tokens = n;
        trace.width = width;
        trace.residual.resize(n * width * 16);
        const auto result = run(0, n);
        require(trace.valid && trace.count == trace.names.size() && trace.streams > 1, "unexpected trace nodes or shape");
        const float * exported = llama_get_embeddings_layer_inp(ctx, tap);
        require(exported, "missing trace tap");
        double error = 0, spread = 0;
        for (int token = 0; token < n; ++token) {
            for (int i = 0; i < width; ++i) {
                const auto base = token * trace.streams * width + i;
                float sum = 0;
                for (int stream = 0; stream < trace.streams; ++stream) {
                    const float value = trace.residual[base + stream * width];
                    require(std::isfinite(value), "invalid residual");
                    spread = std::max(spread, std::abs(double(value) - trace.residual[base]));
                    sum += value;
                }
                const float expected = sum * (1.0f / trace.streams);
                const float actual = exported[token * width + i];
                require(std::isfinite(actual) && std::isfinite(expected), "invalid mean");
                error = std::max(error, std::abs(double(expected) - actual));
            }
        }
        require(spread > 0 && error <= 1e-5, "stream mean mismatch");
        return {{"completed", trace.names}, {"layers", layers}, {"tap_index", tap}, {"width", width},
                {"tokens", n}, {"streams", trace.streams}, {"max_stream_delta", spread},
                {"mean_max_abs", error}, {"last_width", result.last.size()}};
    }
    const int split = n / 2;
    const auto prefix = run(0, split);
    const auto bytes = llama_state_seq_get_size(ctx, 0);
    require(bytes > 0 && bytes <= 512u * 1024 * 1024, "unexpected snapshot size");
    std::vector<uint8_t> state(bytes);
    require(llama_state_seq_get_data(ctx, state.data(), bytes, 0) == bytes, "short snapshot");
    const auto first = run(split, n);
    require(first.last != prefix.last && first.middle != prefix.middle && first.scores != prefix.scores,
            "unchanged outputs");
    llama_memory_clear(mem, true);
    require(llama_memory_seq_pos_max(mem, 0) == -1 &&
            llama_state_seq_set_data(ctx, state.data(), bytes, 0) == bytes &&
            llama_memory_seq_pos_max(mem, 0) == split - 1, "restore failed");
    const auto second = run(split, n);
    return {{"architecture", arch}, {"parameters", llama_model_n_params(m)}, {"layers", layers},
            {"tap_index", tap}, {"tap_width", width},
            {"last_width", output}, {"logits_width", logits}, {"prompt_tokens", n}, {"prefix_tokens", split},
            {"snapshot_bytes", bytes}, {"last_max_abs", max_delta(first.last, second.last)},
            {"tap_max_abs", max_delta(first.middle, second.middle)},
            {"logits_max_abs", max_delta(first.scores, second.scores)}};
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc >= 4, "expected mode, architecture and GGUF files");
        const std::string mode = argv[1], arch = argv[2];
        require(mode == "inspect" || mode == "prefill" || mode == "extract" || mode == "scan" || mode == "observe",
                "unknown mode");
        require(arch == "qwen4exp" || arch == "muse-glimmer", "unsupported architecture");
        json report = {{"llama_version", llama_version()}, {"shards", json::array()}};
        for (int i = 3; i < argc; ++i) report["shards"].push_back(inspect(argv[i]));
        require(report["shards"][0].value("architecture", "") == arch, "unexpected GGUF architecture");
        if (mode != "inspect") {
            const bool scan = mode == "scan";
            report[scan ? "extract" : mode] = prefill(argv[3], arch, mode);
        }
        std::cout << report.dump() << std::endl;
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    llama_backend_free();
    return status;
}
