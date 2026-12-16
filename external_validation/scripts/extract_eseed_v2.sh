#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:-/path/to/work_dir/public_datasets/eSEE_d}"
archive="${dataset_root}/eSEEd_v2.zip"
expected_md5="f666dcaafe8250b0cc4797430ef65ad0"
temporary="${dataset_root}/.extracted_v2.tmp"
destination="${dataset_root}/extracted_v2"
obsolete="${dataset_root}/obsolete_incomplete"

if [[ ! -f "${archive}" ]]; then
    echo "Missing ${archive}" >&2
    exit 1
fi
echo "${expected_md5}  ${archive}" | md5sum -c -
unzip -t "${archive}"

mkdir -p "${temporary}"
unzip -o "${archive}" data_v2.mat readme.txt -d "${temporary}"
test -s "${temporary}/data_v2.mat"

if [[ -d "${destination}" ]]; then
    mv "${destination}" "${destination}.previous.$(date +%Y%m%d_%H%M%S)"
fi
mv "${temporary}" "${destination}"

# Preserve earlier incomplete downloads for recovery while removing ambiguity
# from the active dataset directory.
mkdir -p "${obsolete}"
for old_path in \
    "${dataset_root}/eSEEd_v0.1.zip" \
    "${dataset_root}/eSEEd_v0.1.concurrent_partial.zip" \
    "${dataset_root}/.eSEEd_v1.single_stream_partial" \
    "${dataset_root}/.eSEEd_v1.zip.parts" \
    "${dataset_root}/.eSEEd_v2.zip.parts_12_backup"; do
    if [[ -e "${old_path}" ]]; then
        mv "${old_path}" "${obsolete}/"
    fi
done

echo "Verified eSEE-d Version 2 extracted to ${destination}"
