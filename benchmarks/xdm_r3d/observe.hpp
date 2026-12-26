#pragma once

#include <ggml-backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

// D0 observes completed nodes only. It never asks the scheduler to abort execution.
struct BoundaryTrace {
    static constexpr std::array<std::string_view, 6> names = {
        "l_last-15", "layer_inp-16", "l_last-16", "l_last-39", "result_embd_pooled", "result_output"};
    size_t count = 0;
    bool valid = true;
    int width = 0;
    int tokens = 0;
    int streams = 0;
    std::vector<float> residual;

    static bool observe(ggml_tensor * t, bool ask, void * user) noexcept {
        auto & self = *static_cast<BoundaryTrace *>(user);
        const std::string_view name(t->name);
        if (ask) return std::find(names.begin(), names.end(), name) != names.end();
        if (self.count >= names.size() || name != names[self.count++]) {
            self.valid = false;
            return true;
        }
        if (name == names.front()) {
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != self.width ||
                    t->ne[1] < 2 || t->ne[1] > 16 || t->ne[2] != self.tokens || t->ne[3] != 1) {
                self.valid = false;
                return true;
            }
            self.streams = int(t->ne[1]);
            ggml_backend_tensor_get(t, self.residual.data(), 0, self.tokens * self.width * self.streams * sizeof(float));
        }
        return true;
    }
};
