// Offline only. Driver checks both immutable GGUFs before opening the read-only sandbox.
#include "../xdm_r3d2/heads.hpp"

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);

static void serve(char ** argv) {
    json bundle;
    const auto heads = load_heads(bundle);
    require(std::getenv("XDM_PREFIX_16") && std::getenv("XDM_D2C_SKIP") && std::getenv("XDM_D2C_DEMAND") &&
            inspect(argv[3]).at("architecture") == "qwen4exp", "wrong profile");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[3], mp), llama_model_free);
    require(model && llama_model_n_layer(model.get()) == 40 && llama_model_n_embd(model.get()) == WIDTH &&
            llama_model_n_embd_out(model.get()) == WIDTH && llama_internal_get_tensor_map(model.get()).size() == 356,
            "bad model or binding count");
    Guard guard;
    with_prefill(model.get(), true, false, Guard::check, &guard, [&](auto prefill) {
        std::cout << json{{"ready", true}, {"shards", bundle.at("shards")}}.dump() << std::endl;
        std::string line;
        int count = 0;
        while (std::getline(std::cin, line)) {
            if (line == "null") {
                rusage usage{};
                require(getrusage(RUSAGE_SELF, &usage) == 0, "no resource counters");
                std::cout << json{{"calls", count}, {"peak_kib", usage.ru_maxrss}}.dump() << std::endl;
                return;
            }
            require(++count <= 600 && line.size() <= 4096, "unexpected benchmark size");
            const auto sample = prefill(json::parse(line).get<std::string>());
            require(!guard.invalid && guard.outputs == count && guard.layers == count*16, "bad prefix graph");
            std::cout << decisions(heads, {sample}, false).at(0).dump() << std::endl;
        }
        require(false, "missing final count request");
    });
}

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc == 5 && std::string_view(argv[2]) == "qwen4exp", "expected two shards");
        serve(argv);
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    llama_backend_free();
    return status;
}
