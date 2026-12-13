#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f /usr/include/python3.12/Python.h ]]; then
  exit 0
fi
package_version="$(dpkg-query -W -f='${Version}' libpython3.12-stdlib)"
mkdir -p build/python-dev
cd build/python-dev
apt-get download "libpython3.12-dev=$package_version"
dpkg-deb -x "libpython3.12-dev_${package_version}_$(dpkg --print-architecture).deb" root
