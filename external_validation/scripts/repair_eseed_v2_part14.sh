#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:-/path/to/work_dir/public_datasets/eSEE_d}"
part="${dataset_root}/.eSEEd_v2.zip.parts/part_014.partial"
completed="${dataset_root}/.eSEEd_v2.zip.parts/part_014"
repair_dir="${dataset_root}/.eSEEd_v2.zip.parts/.part_014_repair"
url="https://zenodo.org/api/records/7794625/files/eSEEd_v2.zip/content"
full_start=1759818116
full_end=1885519409
expected_length=$((full_end - full_start + 1))

test -f "${part}"
existing="$(stat -c %s "${part}")"
missing_start=$((full_start + existing))
if ((missing_start > full_end)); then
    test "${existing}" -eq "${expected_length}"
    mv "${part}" "${completed}"
    exit 0
fi

mkdir -p "${repair_dir}"
connections=8
remaining=$((full_end - missing_start + 1))
chunk=$(( (remaining + connections - 1) / connections ))
for ((index = 0; index < connections; index++)); do
    start=$((missing_start + index * chunk))
    end=$((start + chunk - 1))
    if ((end > full_end)); then end="${full_end}"; fi
    if ((start > full_end)); then break; fi
    (
        target="${repair_dir}/$(printf '%03d' "${index}")"
        curl -L --fail --retry 30 --retry-delay 10 \
            --range "${start}-${end}" --output "${target}.partial" "${url}"
        test "$(stat -c %s "${target}.partial")" -eq "$((end - start + 1))"
        mv "${target}.partial" "${target}"
    ) &
done
wait

for suffix in "${repair_dir}"/[0-9][0-9][0-9]; do
    cat "${suffix}" >> "${part}"
done
test "$(stat -c %s "${part}")" -eq "${expected_length}"
mv "${part}" "${completed}"
rm -rf "${repair_dir}"
echo "Repaired part_014 (${expected_length} bytes)."
