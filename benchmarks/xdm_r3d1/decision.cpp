// Isolated CPU-only D1 experiment. No sampling, continuation, state files or live endpoints.
#include "run.hpp"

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
