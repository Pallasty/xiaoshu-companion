#pragma once

#include "../xdm_r3/probe.hpp"

#include <cstdlib>
#include <functional>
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

// Hand a synchronous prefill function to the caller only while the owning context lives.
template<class Consumer>
static void with_prefill(llama_model * model, bool prefix, bool observe,
                         ggml_backend_sched_eval_callback callback, void * user, Consumer consume) {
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
    cp.cb_eval = callback;
    cp.cb_eval_user_data = user;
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
    const auto * vocab = llama_model_get_vocab(model);
    using Clock = std::chrono::steady_clock;
    auto prefill = [&](const std::string & text) -> Sample {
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
        return {std::move(trace), std::move(mean), ms};
    };
    consume(prefill);
}

static inline std::vector<Sample> run(llama_model * model, const json & texts, bool prefix, bool observe,
                               ggml_backend_sched_eval_callback callback = nullptr, void * user = nullptr,
                               const std::function<void(size_t)> & post_sample = {}) {
    std::vector<Sample> results;
    with_prefill(model, prefix, observe, callback, user, [&](auto prefill) {
        for (const auto & entry : texts) {
            results.push_back(prefill(entry.get_ref<const std::string &>()));
            if (post_sample) post_sample(results.size());
            if (results.size() % 24 == 0) std::cerr << (prefix ? "prefix " : "full ") << results.size() << '/' << texts.size() << '\n';
        }
    });
    return results;
}
