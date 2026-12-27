// D2B: correlate real GGUF entries with sources of scheduled prefix nodes.
#include "../xdm_r3d1/run.hpp"

#include <set>

struct Inventory {
    json tensors = json::array();
    std::set<std::string> sources;

    void inspect_directory(const char * path, int shard) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
            gguf_init_from_file(path, {true, nullptr}), gguf_free);
        auto * g = file.get();
        require(g, "invalid GGUF");
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            tensors.push_back({{"name", gguf_get_tensor_name(g, i)}, {"shard", shard},
                               {"type", ggml_type_name(gguf_get_tensor_type(g, i))},
                               {"offset", gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i)},
                               {"bytes", gguf_get_tensor_size(g, i)}});
        }
    }

    // ask=true identifies dependencies, not completion. Never interrupt execution.
    static bool collect(ggml_tensor * t, bool ask, void * user) {
        if (!ask) return true;
        auto & inv = *static_cast<Inventory *>(user);
        for (auto * src : t->src) {
            if (!src) continue;
            if (src->view_src) src = src->view_src;
            if (src->buffer && ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                inv.sources.insert(src->name);
            }
        }
        return false;
    }
};

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    }, nullptr);
    llama_backend_init();
    int status = 0;
    try {
        require(argc == 5 && std::string_view(argv[2]) == "qwen4exp", "expected Qwen4 and two GGUFs");
        Inventory inv;
        json info = {inspect(argv[3]), inspect(argv[4])};
        require(info[0].at("architecture") == "qwen4exp", "unexpected architecture");
        inv.inspect_directory(argv[3], 1);
        inv.inspect_directory(argv[4], 2);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.use_extra_bufts = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[3], mp), llama_model_free);
        require(model && llama_model_n_layer(model.get()) == 40 && llama_model_n_embd(model.get()) == WIDTH,
                "unexpected model");
        const auto rows = run(model.get(), {"你好！", "小舒，三排椅子，每排四把，一共几把？"}, true, false,
                              Inventory::collect, &inv);
        require(rows.size() == 2 && rows[0].mean != rows[1].mean, "invalid probe");
        std::cout << json{{"shards", info}, {"tensors", inv.tensors}, {"sources", inv.sources}}.dump() << '\n';
    } catch (const std::exception & error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    llama_backend_free();
    return status;
}
