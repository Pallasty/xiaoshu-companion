#!/usr/bin/env bash
# Build an isolated, disposable CPU runtime from local tracked files only.
set -euo pipefail
src=${1:?trusted llama.cpp checkout required}
out=${2:?new experiment directory required}
rev=6a72ead8115d17ffe8d37bd32d49cd1135548f96
here=$(cd "$(dirname "$0")" && pwd)
mkdir -m 700 -- "$out"
out=$(realpath "$out")
mkdir "$out/src"
git -C "$src" archive "$rev" | tar -xf - -C "$out/src"
patch --batch --fuzz=0 -p1 -d "$out/src" < "$here/prefix.patch"
# Pin the insertion point as well as the revision: this minimal patch has no upstream context lines.
patched=cc06d3e32c0df5c5d217e0913b9829cd8894079806e5de1bf57342619c7de54f
(cd "$out/src" && echo "$patched  src/models/qwen4exp.cpp" | sha256sum -c -)
case ${3:-d1} in
    d1) ;;
    d2c|d2c-plus)
        extra="$here/../xdm_r3d2c"
        patch --batch --fuzz=0 -p1 -d "$out/src" < "$extra/load.patch"
        (cd "$out/src" && sha256sum -c "$extra/patched.sha256")
        if [[ $3 == d2c-plus ]]; then
            extra="${extra}_plus"
            cp "$extra/xdm-ple.hpp" "$out/src/src/models/"
            patch --batch --fuzz=0 -p1 -d "$out/src" < "$extra/working.patch"
            (cd "$out/src" && sha256sum -c "$extra/patched.sha256")
        fi ;;
    *) echo 'Unknown experimental build profile' >&2; exit 2 ;;
esac
# No access to the live runtime, GPU devices, credentials or network during compilation.
box=(bwrap --unshare-all --die-with-parent --ro-bind /usr /usr --symlink usr/lib /lib
     --symlink usr/lib64 /lib64 --symlink usr/bin /bin --ro-bind /etc/ld.so.cache /etc/ld.so.cache
     --proc /proc --dev /dev --tmpfs /tmp --bind "$out" /exp --chdir /exp
     --clearenv --setenv PATH /usr/bin:/bin --setenv HOME /tmp)
"${box[@]}" cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
"${box[@]}" cmake --build build --target llama --parallel 16
