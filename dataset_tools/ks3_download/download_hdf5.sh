#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
remote_path='/astribot-data-production/data_production/trans_hdf5'
remote_root="ks3://stardust$remote_path"
dataset_root='ks3://stardust/ks3-regular/data_infra/dataset'
ks3util=${KS3UTIL:-/home/astribot/ks3/ks3util}
ks3_jobs=${KS3_JOBS:-12}
ks3_parallel=${KS3_PARALLEL:-6}
ks3=("$ks3util" --config-file "${KS3_CONFIG_FILE:-$HOME/.ks3utilconfig}")
ks3+=(--pb-output-mode=newline)
if [[ ${KS3_QUICK_CHECK:-0} == 1 ]]; then ks3+=(--retry-times=1 --connect-timeout=5 --read-timeout=5); fi

dataset_exists() {
    local task=$1 source_uri listing
    source_uri="$dataset_root/$task/lerobot_so3_data_30hz/"
    listing=$("${ks3[@]}" ls --directory "$source_uri") || return 2
    [[ "$listing" == *"$source_uri"* ]]
}

show_dataset_status() {
    local task=$1 status
    if dataset_exists "$task"; then
        printf '配套 LeRobot 数据：有（%s/%s/lerobot_so3_data_30hz/）\n' "$dataset_root" "$task"
    else
        status=$?
        if (( status == 1 )); then
            printf '配套 LeRobot 数据：无（%s/%s/lerobot_so3_data_30hz/）\n' "$dataset_root" "$task"
        else
            printf '配套 LeRobot 数据：查询失败（%s/%s/lerobot_so3_data_30hz/）\n' "$dataset_root" "$task" >&2
        fi
    fi
}

download_dataset() {
    local task=$1 base_destination=$2 source_uri destination status part
    local dataset_uri="$dataset_root/$task/lerobot_so3_data_30hz"
    source_uri="$dataset_uri/"
    destination="$base_destination/$task/lerobot_so3_data_30hz"
    if dataset_exists "$task"; then
        printf '配套 LeRobot 数据：有（%s）\n' "$source_uri"
    else
        status=$?
        if (( status == 1 )); then
            printf '配套 LeRobot 数据：无（%s）\n' "$source_uri"
            if [[ "$action" == get ]]; then return 0; fi
        else
            printf '配套 LeRobot 数据：查询失败（%s）\n' "$source_uri" >&2
        fi
        echo "未找到配套数据目录：$source_uri" >&2
        return 1
    fi
    mkdir -p -- "$destination"
    for part in data meta; do
        printf '下载配套数据 %s/%s/ → %s/%s/\n' "$dataset_uri" "$part" "$destination" "$part"
        "${ks3[@]}" cp -u --update-rule=5 -r "$dataset_uri/$part/" "$destination/$part/" \
            -j "$ks3_jobs" --parallel "$ks3_parallel"
    done
    printf '已跳过配套视频目录 %s/videos/\n' "$dataset_uri"
}

usage() {
    cat <<'EOF'
列出远端任务     download_hdf5.sh list
列出任务内文件   download_hdf5.sh list <任务名>
检查配套数据     download_hdf5.sh status <任务名>
下载任务及配套数据 download_hdf5.sh get <任务名> [本地数据根目录]
下载单条轨迹     download_hdf5.sh get <任务名>/hdf5/<文件名> [本地数据根目录]
单独下载配套数据 download_hdf5.sh dataset <任务名> [本地数据根目录]

也可直接粘贴 list 输出的完整 KS3 地址。默认写入项目的 data/<任务名>/。
EOF
}

action=${1:-list}
case "$action" in
    -h|--help) usage; exit 0 ;;
    list) (( $# <= 2 )) || { usage >&2; exit 2; } ;;
    get|dataset|status|compare-crc|sync-hdf5) (( $# >= 2 && $# <= 3 )) || { usage >&2; exit 2; } ;;
    *) usage >&2; exit 2 ;;
esac

source_path=${2:-}
source_path=${source_path%/}
if [[ -z "$source_path" || "$source_path" == "$remote_root" || "$source_path" == "$remote_path" ]]; then
    [[ "$action" == list ]] || { echo '请指定要下载的任务名。' >&2; exit 2; }
    exec "${ks3[@]}" ls --directory "$remote_root/"
fi
relative=${source_path#"$remote_root/"}
relative=${relative#"$remote_path/"}
task=${relative%%/*}
if [[ -z "$task" || "$task" == . || "$task" == .. || "$task" == *:* ]]; then
    echo '任务路径无效。' >&2
    exit 2
fi
remote_dir="$remote_root/$task/hdf5/"
if [[ "$action" == compare-crc ]]; then
    [[ $# == 3 && "$relative" =~ ^[^/]+/hdf5/[^/]+\.(hdf5|h5)$ ]] || exit 2
    metadata=$("${ks3[@]}" stat "$remote_root/$relative")
    shopt -s nocasematch
    crc_field='x-kss-hash-crc64ecma[[:space:]]*:[[:space:]]*([0-9]+)'
    if [[ "$metadata" =~ $crc_field ]]; then
        remote_crc=${BASH_REMATCH[1]}
        local_hash=$("${ks3[@]}" hash "$3" --type=crc64)
        hash_field='CRC64-ECMA[[:space:]]*:[[:space:]]*([0-9]+)'
        [[ "$local_hash" =~ $hash_field ]] || { echo '无法读取本地 CRC64' >&2; exit 1; }
        if [[ "${BASH_REMATCH[1]}" == "$remote_crc" ]]; then echo crc-match; fi
    fi
    exit 0
elif [[ "$action" == sync-hdf5 ]]; then
    [[ "$relative" == "$task" && $# == 3 ]] || { usage >&2; exit 2; }
    destination="$3/$task/hdf5"
    mkdir -p -- "$destination"
    printf '并发比对并补下 HDF5 文件：%s → %s/\n' "$remote_dir" "$destination"
    "${ks3[@]}" cp -u --update-rule=5 -r --include '*.hdf5' --include '*.h5' \
        -j "$ks3_jobs" "$remote_dir" "$destination/" --parallel "$ks3_parallel"
    exit 0
elif [[ "$action" == status ]]; then
    [[ "$relative" == "$task" ]] || { usage >&2; exit 2; }
    if dataset_exists "$task"; then
        printf 'available\n'
    else
        status=$?
        if (( status == 1 )); then printf 'missing\n'; else exit 2; fi
    fi
    exit 0
elif [[ "$action" == dataset ]]; then
    [[ "$relative" == "$task" ]] || { usage >&2; exit 2; }
    download_dataset "$task" "${3:-$project_dir/data}"
    exit 0
elif [[ "$relative" == "$task" || "$relative" == "$task/hdf5" ]]; then
    if [[ "$action" == list ]]; then
        show_dataset_status "$task"
        exec "${ks3[@]}" ls "$remote_dir" --include '*.hdf5' --include '*.h5'
    fi
    source_uri="$remote_dir"
    options=(-r --include '*.hdf5' --include '*.h5' -j "$ks3_jobs")
elif [[ "$action" == get && "$relative" =~ ^[^/]+/hdf5/([^/]+\.(hdf5|h5))$ ]]; then
    filename=${BASH_REMATCH[1]}
    source_uri="$remote_dir$filename"
    options=()
else
    usage >&2
    exit 2
fi

if [[ "$action" == get && "$relative" =~ ^[^/]+/hdf5/([^/]+\.(hdf5|h5))$ ]]; then
    show_dataset_status "$task"
fi

destination="${3:-$project_dir/data}/$task/hdf5"
mkdir -p -- "$destination"
printf '下载 %s → %s/\n' "$source_uri" "$destination"
# 与本机 cp_from_ks3.sh 相同，使用 ks3util 增量下载和分片并发。
"${ks3[@]}" cp -u --update-rule=5 "${options[@]}" "$source_uri" "$destination/" \
    --parallel "$ks3_parallel"
if [[ "$action" == get && ( "$relative" == "$task" || "$relative" == "$task/hdf5" ) ]]; then
    download_dataset "$task" "${3:-$project_dir/data}"
fi
