#!/bin/sh
# Download the pinned ONNX Runtime C/C++ release for this machine into edge/cpp/third_party/
# (git-ignored) and verify its SHA-256 before extracting. The version matches the onnxruntime
# Python wheel in uv.lock, so the C++ runner and the Python reference run the same kernels.
set -eu

VERSION=1.32.0
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)
    NAME="onnxruntime-osx-arm64-${VERSION}"
    SHA256=8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043
    ;;
  Linux-x86_64)
    NAME="onnxruntime-linux-x64-${VERSION}"
    SHA256=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
    ;;
  *)
    echo "fetch_onnxruntime.sh: no pinned ONNX Runtime build for $(uname -s)-$(uname -m)" >&2
    exit 2
    ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
DEST="${HERE}/third_party"
URL="https://github.com/microsoft/onnxruntime/releases/download/v${VERSION}/${NAME}.tgz"
ARCHIVE="${DEST}/${NAME}.tgz"

if [ -f "${DEST}/${NAME}/.verified" ] && [ "$(cat "${DEST}/${NAME}/.verified")" = "${SHA256}" ]; then
  echo "${DEST}/${NAME}"
  exit 0
fi

mkdir -p "${DEST}"
if [ ! -f "${ARCHIVE}" ]; then
  curl -fsSL --retry 3 -o "${ARCHIVE}.part" "${URL}"
  mv "${ARCHIVE}.part" "${ARCHIVE}"
fi

if command -v sha256sum >/dev/null 2>&1; then
  ACTUAL=$(sha256sum "${ARCHIVE}" | cut -d' ' -f1)
else
  ACTUAL=$(shasum -a 256 "${ARCHIVE}" | cut -d' ' -f1)
fi
if [ "${ACTUAL}" != "${SHA256}" ]; then
  echo "fetch_onnxruntime.sh: ${NAME}.tgz has sha256 ${ACTUAL}, expected ${SHA256}" >&2
  rm -f "${ARCHIVE}"
  exit 1
fi

rm -rf "${DEST:?}/${NAME}"
tar -xzf "${ARCHIVE}" -C "${DEST}" --no-same-owner "${NAME}"
printf '%s' "${SHA256}" > "${DEST}/${NAME}/.verified"
echo "${DEST}/${NAME}"
