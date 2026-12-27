// D2A: read-only offline classifier. No generation, permissions, tools or persisted states.
#include "heads.hpp"

static json classify(char ** argv, const json & request) {
    json bundle;
    const auto heads = load_heads(bundle);
    const auto & texts = request.at("texts");
    require(texts.is_array() && !texts.empty() && texts.size() <= 121, "invalid request count");
    const bool audit = request.value("audit", false);
    for (int i = 0; i < 2; ++i) {
        std::ifstream shard(argv[3+i], std::ios::binary);
        require(digest(shard) == bundle.at("shards").at(i), "model digest mismatch");
    }
    require(inspect(argv[3]).at("architecture") == "qwen4exp", "unexpected architecture");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[3], mp), llama_model_free);
    require(model && llama_model_n_layer(model.get()) == 40 && llama_model_n_embd(model.get()) == WIDTH &&
            llama_model_n_embd_out(model.get()) == WIDTH, "unexpected model shape");
    Guard guard;
    auto samples = run(model.get(), texts, true, false, Guard::check, &guard);
    require(!guard.invalid && guard.outputs == int(texts.size()) && guard.layers == guard.outputs*16,
            "not a prefix-only graph");
    return decisions(heads, samples, audit);
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc == 5 && std::string_view(argv[2]) == "qwen4exp", "expected two Qwen4 shards");
        std::cout << classify(argv, json::parse(std::cin)).dump() << '\n';
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    llama_backend_free();
    return status;
}
