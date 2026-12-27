// D2A: read-only offline classifier. No generation, permissions, tools or persisted states.
#include "../xdm_r3d1/run.hpp"
#include <openssl/evp.h>

#include <fstream>
#include <iomanip>
#include <sstream>

using Vector = std::vector<double>;
using Names = std::vector<std::string>;
const std::map<std::string, Names> labels = {
    {"task", {"coding", "creative", "knowledge", "personal", "reasoning", "vision"}},
    {"difficulty", {"hard", "simple", "standard"}},
    {"flat_tool", {"ACTION_REQUEST", "CLARIFICATION", "HOME_READ", "NONE", "PERSONAL_MEMORY", "PROVIDED", "PUBLIC_LOOKUP"}},
};

static std::string digest(std::istream & in) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) == 1, "digest init failed");
    std::vector<char> buf(1024*1024);
    while (in.read(buf.data(), buf.size()) || in.gcount()) {
        require(EVP_DigestUpdate(ctx.get(), buf.data(), in.gcount()) == 1, "digest update failed");
    }
    unsigned char bytes[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    require(in.eof() && !in.bad() && EVP_DigestFinal_ex(ctx.get(), bytes, &len) == 1 && len == 32, "digest failed");
    std::ostringstream out;
    for (unsigned i = 0; i < len; ++i) out << std::hex << std::setfill('0') << std::setw(2) << unsigned(bytes[i]);
    return out.str();
}

static Vector vector_of(const json & data) {
    require(data.is_array() && data.size() == WIDTH, "bad head width");
    Vector result;
    for (const auto & x : data) {
        require(x.is_number() && std::isfinite(x.get<double>()), "bad head value");
        result.push_back(x.get<double>());
    }
    return result;
}

static void unit(Vector & x) {
    double sum = 0;
    for (double v : x) sum += v*v;
    const double length = std::sqrt(sum);
    require(std::isfinite(length) && length > 1e-12, "collapsed input");
    for (double & v : x) v /= length;
}

struct Head {
    Vector center;
    std::vector<Vector> weights;

    Head(const json & data, const Names & expected) : center(vector_of(data.at("center"))) {
        require(data.size() == 3 && data.at("labels") == expected, "invalid label order");
        const auto & w = data.at("weights");
        require(w.is_array() && w.size() == expected.size(), "invalid weight rows");
        for (const auto & row : w) weights.push_back(vector_of(row));
    }

    Vector scores(Vector x) const {
        for (int i = 0; i < WIDTH; ++i) x[i] -= center[i];
        unit(x);
        Vector result;
        for (const auto & row : weights) {
            double sum = 0;
            for (int i = 0; i < WIDTH; ++i) sum += x[i]*row[i];
            require(std::isfinite(sum), "invalid score");
            result.push_back(sum);
        }
        return result;
    }
};

// Guard against accidentally running an unpatched library that returns final embeddings.
struct Guard {
    int layers = 0, outputs = 0;
    bool invalid = false;
    static bool check(ggml_tensor * t, bool ask, void * user) {
        if (!ask) return true;
        auto & guard = *static_cast<Guard *>(user);
        const std::string_view name(t->name);
        if (name.find("l_last-") == 0 && name.find(' ') == name.npos) {
            if (name != "l_last-" + std::to_string(guard.layers % 16)) guard.invalid = true;
            ++guard.layers;
        }
        if (name == "result_output" || name == "h_nextn") guard.invalid = true;
        if (name == "result_embd_pooled") {
            if (t->op != GGML_OP_GET_ROWS || guard.layers != 16*(guard.outputs + 1)) guard.invalid = true;
            ++guard.outputs;
        }
        return false;
    }
};

static json classify(char ** argv, const json & request) {
    const char * expected = std::getenv("XDM_HEAD_SHA256");
    require(expected && std::filesystem::file_size("/heads.json") <= 2*1024*1024, "missing pin or oversized heads");
    std::ifstream input("/heads.json", std::ios::binary);
    std::stringstream buffer;
    buffer << input.rdbuf();
    require(digest(buffer) == expected, "head digest mismatch");
    const auto bundle = json::parse(buffer.str());
    require(bundle.size() == 7 && bundle.at("schema") == 1 && bundle.at("arch") == "qwen4exp" &&
            bundle.at("layer") == 16 && bundle.at("width") == WIDTH && bundle.at("norm") == "l2-center-l2" &&
            bundle.at("heads").size() == labels.size() && bundle.at("shards").is_array() &&
            bundle.at("shards").size() == 2, "head schema mismatch");
    std::map<std::string, Head> heads;
    for (const auto & [key, names] : labels) heads.emplace(key, Head(bundle.at("heads").at(key), names));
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
    json rows = json::array();
    for (const auto & sample : samples) {
        Vector x(sample.mean.begin(), sample.mean.end());
        unit(x);
        json row = {{"execution_authorized", false}};
        for (const auto & [key, head] : heads) {
            auto scores = head.scores(x);
            if (audit) row["scores"][key] = scores;
            const auto winner = std::max_element(scores.begin(), scores.end()) - scores.begin();
            std::sort(scores.rbegin(), scores.rend());
            row[key] = scores[0] - scores[1] > 1e-12 ? labels.at(key)[winner] : "";
        }
        rows.push_back(std::move(row));
    }
    return rows;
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
