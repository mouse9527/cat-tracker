#!/usr/bin/env bash
# Build cat-npu-server for the phones (arm64-v8a, Android) and assemble the
# deploy bundle.  Runs in GitHub Actions; the Mac must not compile (Owner
# rule 2026-11-19).
#
# Env:
#   ANDROID_NDK   path to the NDK (Actions: $ANDROID_NDK_LATEST_HOME)
#   QAIRT_DIR     directory with include/QNN and the runtime libs, as written
#                 by scripts/fetch_qairt.py --headers --runtime-libs 75
#   VERSION       version string (default: git short sha)
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
: "${ANDROID_NDK:?set ANDROID_NDK}"
: "${QAIRT_DIR:?set QAIRT_DIR}"
VERSION="${VERSION:-$(git -C "$here" rev-parse --short HEAD 2>/dev/null || echo dev)}"
build="$here/build-android"
bundle="$here/dist/cat-npu-bundle"

cmake -S "$here" -B "$build" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-31 \
  -DANDROID_STL=c++_static \
  -DCMAKE_BUILD_TYPE=Release \
  -DCAT_NPU_WITH_QNN=ON \
  -DQNN_INCLUDE_DIR="$QAIRT_DIR/include/QNN" \
  -DCAT_NPU_VERSION="$VERSION"
cmake --build "$build" -j"$(nproc 2>/dev/null || echo 4)"

rm -rf "$bundle"
mkdir -p "$bundle"
cp "$build/cat-npu-server" "$bundle/"
"$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip "$bundle/cat-npu-server"
cp "$QAIRT_DIR/lib/aarch64-android/libQnnHtp.so" \
   "$QAIRT_DIR/lib/aarch64-android/libQnnSystem.so" \
   "$QAIRT_DIR/lib/aarch64-android/libQnnHtpV75Stub.so" \
   "$QAIRT_DIR/lib/hexagon-v75/unsigned/libQnnHtpV75Skel.so" \
   "$bundle/"
echo "$VERSION" > "$bundle/VERSION"
(cd "$bundle" && sha256sum cat-npu-server *.so VERSION > SHA256SUMS)
file "$bundle/cat-npu-server" || true
ls -la "$bundle"
