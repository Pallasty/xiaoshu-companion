// Isolated CPU-only D1 experiment. No sampling, continuation, state files or live endpoints.
#include "../xdm_r3/probe.hpp"

#include <cstdlib>
#include <string_view>

constexpr int WIDTH = 2048;
constexpr int STREAMS = 4;
constexpr int LIMIT = 64;

struct Trace {
    int tokens = 0;
    Row residual;
    std::vector<std::string> completed;
    bool valid = true;
    bool output_gather = false;

    static bool observe(ggml_tensor * t, bool ask, void * user) noexcept {
        const std::string_view name(t->name);
        if (ask) {
            // Layout-only aliases such as "l_last-15 (view)" are not layer completions.
            return name.find(' ') == name.npos && (name.find("l_last-") == 0 || name.find("layer_inp-") == 0 ||
                    name.find("result_") == 0 || name == "h_nextn");
        }
        auto & self = *static_cast<Trace *>(user);
        self.completed.emplace_back(name);
        if (name == "result_embd_pooled") self.output_gather = t->op == GGML_OP_GET_ROWS;
        if (name == "l_last-15") {
            self.valid = t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == WIDTH &&
                         t->ne[1] == STREAMS && t->ne[2] == self.tokens && t->ne[3] == 1;
            if (self.valid) ggml_backend_tensor_get(t, self.residual.data(), 0, self.residual.size()*sizeof(float));
        }
        return true; // never use the callback to terminate execution
    }
};

struct Sample {
    Trace trace;
    Row mean;
    double ms;
};

static double verify_mean(const Sample & sample) {
    const auto & trace = sample.trace;
    require(trace.valid && !trace.residual.empty(), "invalid residual shape");
    Row expected(sample.mean.size());
    for (int i = 0; i < trace.tokens; ++i) {
        for (int j = 0; j < WIDTH; ++j) {
            float sum = 0;
            for (int stream = 0; stream < STREAMS; ++stream) {
                sum += trace.residual[(i*STREAMS + stream)*WIDTH + j];
            }
            require(std::isfinite(sum), "invalid residual mean");
            expected[i*WIDTH + j] = sum / STREAMS;
        }
    }
    return max_delta(expected, sample.mean);
}

static std::vector<Sample> run(llama_model * model, const json & texts, bool prefix, bool observe) {
    // The experiment switch stays fixed throughout a context's entire lifetime.
    require((prefix ? setenv("XDM_PREFIX_16", "1", 1) : unsetenv("XDM_PREFIX_16")) == 0, "switch failed");
    Trace trace;
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = LIMIT;
    cp.n_threads = cp.n_threads_batch = 16;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.offload_kqv = cp.op_offload = false;
    if (observe) {
        cp.cb_eval = Trace::observe;
        cp.cb_eval_user_data = &trace;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model, cp), llama_free);
    auto * ctx = context.get();
    require(ctx, "context failed");
    if (!prefix) llama_set_embeddings_layer_inp(ctx, 16, true);
    auto mem = llama_get_memory(ctx);
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(mem && batch, "batch or memory missing");
    std::vector<Sample> results;
    const auto * vocab = llama_model_get_vocab(model);
    using Clock = std::chrono::steady_clock;
    for (const auto & entry : texts) {
        const auto & text = entry.get_ref<const std::string &>();
        require(!text.empty() && text.size() <= 1024, "invalid prompt");
        const auto start = Clock::now();
        llama_memory_clear(mem, true);
        require(llama_memory_seq_pos_max(mem, 0) == -1, "stale sequence");
        llama_token ids[LIMIT];
        const int n = llama_tokenize(vocab, text.data(), text.size(), ids, LIMIT, true, false);
        require(n > 0 && n <= LIMIT, "unexpected token count");
        llama_batch_ext_clear(batch.get());
        for (llama_pos i = 0; i < n; ++i) {
            int idx = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            require(idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, &i) &&
                    llama_batch_ext_set_output_embd(batch.get(), idx, true), "batch setup failed");
        }
        trace = {};
        trace.tokens = n;
        if (observe) trace.residual.resize(n*WIDTH*STREAMS, NAN);
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem, 0) == n - 1, "sequence position mismatch");
        const float * data = prefix ? llama_get_embeddings(ctx) : llama_get_embeddings_layer_inp(ctx, 16);
        require(data, "missing feature rows");
        auto mean = observe ? checked(data, n*WIDTH) : checked(data + (n-1)*WIDTH, WIDTH);
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        results.push_back({std::move(trace), std::move(mean), ms});
        if (results.size() % 24 == 0) std::cerr << (prefix ? "prefix " : "full ") << results.size() << '/' << texts.size() << '\n';
    }
    return results;
}

static json compare(llama_model * model, const json & texts) {
    const auto full = run(model, texts, false, true);
    const auto prefix = run(model, texts, true, true);
    json rows = json::array();
    for (size_t i = 0; i < texts.size(); ++i) {
        const auto & a = full[i];
        const auto & b = prefix[i];
        require(a.trace.tokens == b.trace.tokens && b.trace.output_gather, "token or prefix output op mismatch");
        rows.push_back({{"tokens", a.trace.tokens}, {"full", a.trace.completed}, {"prefix", b.trace.completed},
                        {"full_mean_error", verify_mean(a)}, {"prefix_mean_error", verify_mean(b)},
                        {"residual_max_abs", max_delta(a.trace.residual, b.trace.residual)},
                        {"mean_max_abs", max_delta(a.mean, b.mean)}});
    }
    double replay = 0;
    for (const auto * group : {&full, &prefix}) {
        replay = std::max({replay, max_delta(group->front().mean, group->back().mean),
                           max_delta(group->front().trace.residual, group->back().trace.residual)});
    }
    return {{"rows", rows}, {"replay_max_abs", replay}};
}

static json experiment(const char * path, const json & request) {
    const auto & texts = request.at("texts");
    const auto mode = request.at("mode").get<std::string>();
    require(mode == "trace" || mode == "full" || mode == "prefix", "unknown mode");
    require(texts.is_array() && texts.size() >= 3 && texts.size() <= (mode == "trace" ? 4 : 218) &&
            texts.front() == texts.back(), "unexpected corpus or missing replay");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    auto * m = model.get();
    require(m && llama_model_n_layer(m) == 40 && llama_model_n_embd(m) == WIDTH &&
            llama_model_n_embd_out(m) == WIDTH, "unexpected Qwen4 model");
    if (mode == "trace") return compare(m, texts);
    const auto samples = run(m, texts, mode == "prefix", false);
    rusage usage{};
    require(getrusage(RUSAGE_SELF, &usage) == 0, "no RSS measurement");
    json rows = json::array();
    for (const auto & s : samples) rows.push_back({{"tokens", s.trace.tokens}, {"ms", s.ms}, {"feature", s.mean}});
    return {{"mode", mode}, {"rows", rows}, {"peak_rss_kib", usage.ru_maxrss}};
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc == 5 && std::string_view(argv[1]) == "prefill" && std::string_view(argv[2]) == "qwen4exp",
                "expected Qwen4 prefill with two shards");
        json report = {{"llama_version", llama_version()}, {"shards", {inspect(argv[3]), inspect(argv[4])}}};
        require(report["shards"][0].at("architecture") == "qwen4exp", "unexpected architecture");
        report["experiment"] = experiment(argv[3], json::parse(std::cin));
        std::cout << report.dump() << std::endl;
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    llama_backend_free();
    return status;
}
