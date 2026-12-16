#!/usr/bin/env bash
set -euo pipefail

output_dir="${1:-/path/to/work_dir/public_datasets/eSEE_d}"
parallel_parts="${ESEED_DOWNLOAD_PARTS:-12}"
record_url="https://zenodo.org/api/records/7794625/files"

mkdir -p "${output_dir}"

download_segmented() {
    local filename="$1"
    local size="$2"
    local expected_md5="$3"
    local url="${record_url}/${filename}/content"
    local part_dir="${output_dir}/.${filename}.parts"
    local assembled="${output_dir}/.${filename}.assembling"
    local final="${output_dir}/${filename}"

    if [[ -f "${final}" ]] && echo "${expected_md5}  ${final}" | md5sum -c - >/dev/null 2>&1; then
        echo "${filename}: already complete and verified"
        return
    fi

    mkdir -p "${part_dir}"
    local chunk_size=$(( (size + parallel_parts - 1) / parallel_parts ))
    local index start end

    for ((index = 0; index < parallel_parts; index++)); do
        start=$((index * chunk_size))
        end=$((start + chunk_size - 1))
        if ((end >= size)); then
            end=$((size - 1))
        fi
        if ((start >= size)); then
            break
        fi

        (
            expected_length=$((end - start + 1))
            part="${part_dir}/part_$(printf '%03d' "${index}")"
            if [[ -f "${part}" ]] && [[ "$(stat -c %s "${part}")" -eq "${expected_length}" ]]; then
                exit 0
            fi
            tmp="${part}.partial"
            curl -L --fail --retry 30 --retry-delay 10 \
                --range "${start}-${end}" \
                --output "${tmp}" "${url}"
            actual_length="$(stat -c %s "${tmp}")"
            if [[ "${actual_length}" -ne "${expected_length}" ]]; then
                echo "${filename} part ${index}: expected ${expected_length} bytes, got ${actual_length}" >&2
                exit 1
            fi
            mv "${tmp}" "${part}"
        ) &
    done
    wait

    : > "${assembled}"
    for part in "${part_dir}"/part_*; do
        cat "${part}" >> "${assembled}"
    done

    actual_size="$(stat -c %s "${assembled}")"
    if [[ "${actual_size}" -ne "${size}" ]]; then
        echo "${filename}: expected ${size} bytes, assembled ${actual_size}" >&2
        exit 1
    fi
    echo "${expected_md5}  ${assembled}" | md5sum -c -
    mv "${assembled}" "${final}"
    rm -rf "${part_dir}"
}

archive_selection="${ESEED_ARCHIVES:-v2,v1}"
if [[ ",${archive_selection}," == *",v2,"* ]]; then
    download_segmented "eSEEd_v2.zip" 3016831051 "f666dcaafe8250b0cc4797430ef65ad0"
fi
if [[ ",${archive_selection}," == *",v1,"* ]]; then
    download_segmented "eSEEd_v1.zip" 3078361367 "1bbc5de8b8afd7eb741d2305a326e457"
fi

echo "Selected eSEE-d data archives downloaded and verified."
