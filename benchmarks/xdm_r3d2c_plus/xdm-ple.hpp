// Included only in the pinned, single-request CPU benchmark. No addresses or ids leave the worker.
#pragma once
#include <cstdio>
#include <set>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

static void xdm_ple(const ggml_tensor * table, const std::vector<int32_t> & rows, int64_t tokens) {
    const std::string mode = std::getenv("XDM_WS");
    GGML_ASSERT(mode == "off" || mode == "cap" || mode == "native" || mode == "warm");
    const long page = sysconf(_SC_PAGESIZE);
    const size_t bytes = ggml_row_size(table->type, table->ne[0]);
    GGML_ASSERT(page > 0 && table->nb[1] == bytes && table->data && ggml_backend_buffer_is_host(table->buffer));
    static std::set<uintptr_t> touched;
    static std::set<int32_t> seen_rows;
    std::set<int32_t> unique(rows.begin(), rows.end());
    seen_rows.insert(unique.begin(), unique.end());
    std::set<uintptr_t> pages;
    std::vector<uintptr_t> shortlist;
    const size_t before = touched.size();
    for (int32_t row : rows) {
        GGML_ASSERT(row >= 0 && row < table->ne[1]);
        const auto start = uintptr_t(table->data) + size_t(row)*bytes;
        for (auto addr = start/page*page; addr < start + bytes; addr += page) {
            pages.insert(addr);
            if (touched.insert(addr).second && shortlist.size() < 64) shortlist.push_back(addr);
        }
    }
    size_t hints = 0;
    if (mode == "native" || mode == "warm") {
        llama_prefetch_rows(table, rows.data(), rows.size());
        hints = pages.size(); // requested coverage, not OS delivery
    } else if (mode == "cap") {
        for (auto addr : shortlist) {
            GGML_ASSERT(madvise(reinterpret_cast<void *>(addr), page, MADV_WILLNEED) == 0);
        }
        hints = shortlist.size();
    }
    std::fprintf(stderr, "XDM_WS %lld %ld %zu %zu %zu %zu %zu %zu %zu %zu\n",
                 (long long) tokens, page, bytes, rows.size(), unique.size(), seen_rows.size(),
                 pages.size(), touched.size() - before, touched.size(), hints);
}
