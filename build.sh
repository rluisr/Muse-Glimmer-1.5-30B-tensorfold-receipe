#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
commit=c1b50a18c86cddec26664f6607b8b61b9de65dfd
dest=$root/bin
mkdir -p "$dest"
tmp=$(mktemp -d "$root/build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

fetch() {
  curl -fsSL --retry 4 "$1" -o archive
  echo "$2  archive" | sha256sum -c -
  mkdir -p "$3"
  tar xf archive --strip-components=1 --no-same-owner -C "$3"
}

fetch https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz 1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026 zig
fetch "https://codeload.github.com/ashhart/TensorFold/tar.gz/$commit" 4e354ee2f5482f682c6f7c394763e165de40e2a09cbbc8422ad80e78c2592911 src
base=https://developer.download.nvidia.com/compute/cuda/redist
curl -fsSL --retry 4 "$base/redistrib_13.1.1.json" -o cuda.json
echo '97cf605ccc4751825b1865f4af571c9b50dd29ffd13e9a38b296a9ecb1f0d422  cuda.json' | sha256sum -c -
for pkg in cuda_cccl cuda_crt cuda_cudart libnvvm cuda_nvcc libcublas; do
  read -r path hash < <(python3 -c 'import json,sys; p=json.load(open("cuda.json"))[sys.argv[1]]["linux-x86_64"]; print(p["relative_path"], p["sha256"])' "$pkg")
  fetch "$base/$path" "$hash" cuda
done
export PATH="$tmp/cuda/bin:$PATH" ZIG_GLOBAL_CACHE_DIR="$tmp/cache"
cd src
patch --batch --fuzz=0 -p1 < "$root/muse-quant.patch"
../zig/zig build test-muse-glimmer-cuda-host test-cuda-aliases-host -j4 --summary failures
nice -n 10 ../zig/zig build native -j8 -Doptimize=safe -Dnvcc="$tmp/cuda/bin/nvcc" -Dsm=120 -p ../out --summary failures
../cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120a -Xcompiler=-fPIC -shared -Izig/kernels/cuda \
  -L../cuda/lib -lcublasLt -o ../libmuse.so zig/kernels/cuda/muse_glimmer/fp4.cu
../cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120a -Izig/kernels/cuda -L../cuda/lib -lcublasLt \
  -o "$root/export-nvfp4" "$root/export.cu"
install -Dm644 ../cuda/lib/libcublasLt.so.13 "$dest/libcublasLt.so.13"
install -m755 ../libmuse.so "$dest/libmuse.so"
install -m755 ../out/native/bin/tensorfold-native "$dest/tensorfold-native"
