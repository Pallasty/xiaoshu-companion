// Linux CPU experiment only. The driver verifies both immutable shards before the four runs.
#include "../xdm_r3d2/heads.hpp"

// Test-only accessor exported by the pinned llama.cpp revision (src/llama-model.h).
const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);

static json bindings(const llama_model * model) {
    json weights = json::object();
    for (const auto & [name, t] : llama_internal_get_tensor_map(model)) {
        require(t && t->data && t->buffer && name == t->name && !weights.contains(name) &&
                ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                "duplicate or unbound weight");
        weights[name] = ggml_nbytes(t);
    }
    return weights;
}

// smaps reports process residency, not the machine's page cache. Sum split VMAs by basename.
static json resources(char ** argv) {
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "no process accounting");
    std::ifstream in("/proc/self/smaps");
    json result = {{"minor", usage.ru_minflt}, {"major", usage.ru_majflt}, {"peak_kib", usage.ru_maxrss}};
    std::string line, shard;
    while (std::getline(in, line)) {
        if (line.find('-') < line.find(' ')) {
            shard.clear();
            for (int i = 0; i < 2; ++i) {
                if (line.find(std::filesystem::path(argv[3+i]).filename().string()) != line.npos)
                    shard = i ? "ple_kib" : "main_kib";
            }
        } else if (!shard.empty() && line.rfind("Rss:", 0) == 0) {
            result[shard] = result.value(shard, 0L) + std::stol(line.substr(4));
        }
    }
    require(in.eof(), "cannot read smaps");
    return result;
}

#include "../xdm_r3d2c_plus/working.hpp"

static std::string fingerprint(const Row & values) {
    std::istringstream stream(std::string(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(float)));
    return digest(stream);
}

struct Audit {
    json evidence = json::object();
    static bool collect(ggml_tensor * t, bool ask, void * user) {
        const std::string_view name(t->name);
        if (ask) return name == "model.input_embed" || name == "ple_embd" || name == "l_last-15" ||
                        name == "result_embd_pooled";
        auto & audit = *static_cast<Audit *>(user);
        require(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "invalid boundary");
        Row values(ggml_nelements(t));
        ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
        checked(values.data(), values.size());
        audit.evidence[t->name].push_back({{"elements", values.size()}, {"digest", fingerprint(values)}});
        return true;
    }
};

static json measure(char ** argv, const json & request) {
    json bundle;
    const auto heads = load_heads(bundle);
    require(request.at("shards") == bundle.at("shards") && inspect(argv[3]).at("architecture") == "qwen4exp",
            "model identity mismatch");
    const auto & texts = request.at("texts");
    const char * mode = std::getenv("XDM_WS");
    require(texts.is_array() && texts.size() == (mode ? 130 : 122), "unexpected sample count");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    using Clock = std::chrono::steady_clock;
    json data;
    data["before"] = resources(argv);
    const auto start = Clock::now();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[3], mp), llama_model_free);
    data["load_ms"] = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    require(model && llama_model_n_layer(model.get()) == 40 && llama_model_n_embd(model.get()) == WIDTH &&
            llama_model_n_embd_out(model.get()) == WIDTH, "unexpected model");
    data["loaded"] = resources(argv);
    data["weights"] = bindings(model.get());
    std::function<void(size_t)> post_sample;
    if (mode) {
        require(data["weights"].size() == 356, "expected selective bindings");
        data["warm_ms"] = 0;
        if (std::string_view(mode) == "warm") {
            const auto begin = Clock::now();
            warm_main(model.get());
            data["warm_ms"] = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        }
        post_sample = [&](size_t i) {
            if (i == 0 || i == 1 || i == 61 || i == 121 || i == 126 || i == 130)
                data["curve"][std::to_string(i)] = snapshot(argv);
        };
        post_sample(0);
    }
    Guard guard;
    auto samples = run(model.get(), texts, true, false, Guard::check, &guard, post_sample);
    require(!guard.invalid && guard.outputs == int(texts.size()) && guard.layers == guard.outputs*16,
            "not a prefix-only graph");
    data["after"] = resources(argv);
    data["decisions"] = decisions(heads, samples, true);
    for (const auto & s : samples) {
        data["rows"].push_back({{"feature", fingerprint(s.mean)}, {"tokens", s.trace.tokens}, {"ms", s.ms}});
    }
    // Deliberately after all RSS, fault and latency snapshots. No vector leaves this process.
    Audit audit;
    run(model.get(), request.at("audit"), true, false, Audit::collect, &audit);
    data["audit"] = audit.evidence;
    return data;
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc == 5 && std::string_view(argv[2]) == "qwen4exp", "expected two Qwen4 shards");
        std::cout << measure(argv, json::parse(std::cin)).dump() << '\n';
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
