#!/usr/bin/env bash
# Obtain test dependencies inside tests/build, without changing system packages.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
dependencies="$project/tests/build/dependencies"
mkdir -p "$dependencies"
cd "$dependencies"
if [[ ! -d pythia8318 ]]; then
    git clone --depth 1 --branch pythia8318 https://gitlab.com/Pythia8/releases.git pythia8318
fi
revision=$(git -C pythia8318 rev-parse HEAD)
[[ "$revision" == 1e5ae092f8629cab19646fec03338ab2c47fec31 ]]
if [[ ! -f system/usr/include/boost/multiprecision/cpp_dec_float.hpp || ! -f system/usr/bin/cmake ||
      ! -f system/usr/lib/x86_64-linux-gnu/librhash.so.0 ||
      ! -f system/usr/lib/x86_64-linux-gnu/libjsoncpp.so.25 ]]; then
    apt-get download libboost1.83-dev cmake cmake-data librhash0 libjsoncpp25
    for package in ./*.deb; do
        dpkg-deb -x "$package" system
    done
fi
if [[ ! -f pythia8318/lib/libpythia8.so ]]; then
    cd pythia8318
    ./configure > ../pythia-configure.log 2>&1
    make -j"${BUILD_JOBS:-4}" > ../pythia-build.log 2>&1
fi
