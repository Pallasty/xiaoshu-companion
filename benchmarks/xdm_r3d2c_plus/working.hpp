#pragma once

#include <sys/mman.h>
#include <unistd.h>

// Populate only bound main-shard tensor pages. This does not lock them or change the file.
static void warm_main(const llama_model * model) {
    const long page = sysconf(_SC_PAGESIZE);
    require(page > 0, "invalid page size");
    for (const auto & [name, t] : llama_internal_get_tensor_map(model)) {
        if (name == "per_layer_token_embd.weight") continue;
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(t->data);
        const auto start = ptr / page * page;
        require(madvise(reinterpret_cast<void *>(start), ptr - start + ggml_nbytes(t), MADV_POPULATE_READ) == 0,
                "cannot populate retained main weights");
    }
}

static json snapshot(char ** argv) {
    json result = resources(argv);
    std::ifstream in("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Pss:", 0) == 0) result["pss_kib"] = std::stol(line.substr(4));
        if (line.rfind("Rss:", 0) == 0) result["rss_kib"] = std::stol(line.substr(4));
    }
    require(result.contains("rss_kib") && result.contains("pss_kib"), "missing smaps_rollup");
    return result;
}
