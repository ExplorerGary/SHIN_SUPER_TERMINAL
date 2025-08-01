#!/bin/bash

# === CONFIGS ===
SCRIPT_PATH="/gpfsnyu/scratch/zg2598/Qwen/Qwen_Scripts/entropy_main.py"  # 修改为你的 entropy 主程序
SCALING_VALUES=(256 1000 10000 None)  # 注意：bash 不支持 1e4 写法，请用整数写法

echo "RUNNING entropy batch analysis, which abs disabled..."
USE_ABS=false  # 是否加上 --abs_enabled

for scaling in "${SCALING_VALUES[@]}"; do
    echo "==============================="
    echo "Starting entropy analysis with scaling=${scaling}"

    CMD="python ${SCRIPT_PATH}"

    if [[ "$scaling" != "None" ]]; then
        CMD+=" --scaling ${scaling}"
        CMD+=" --scaling_str ${scaling}"
    fi

    if [[ "$USE_ABS" == true ]]; then
        CMD+=" --abs_enabled"
    fi

    echo "Running command:"
    echo "$CMD"
    eval "$CMD"

    echo "Finished run with scaling=${scaling}"
    echo "==============================="
    echo ""
done

echo "RUNNING entropy batch analysis, which abs enabled..."
USE_ABS=true  # 是否加上 --abs_enabled

for scaling in "${SCALING_VALUES[@]}"; do
    echo "==============================="
    echo "Starting entropy analysis with scaling=${scaling}"

    CMD="python ${SCRIPT_PATH}"

    if [[ "$scaling" != "None" ]]; then
        CMD+=" --scaling ${scaling}"
        CMD+=" --scaling_str ${scaling}"
    fi

    if [[ "$USE_ABS" == true ]]; then
        CMD+=" --abs_enabled"
    fi

    echo "Running command:"
    echo "$CMD"
    eval "$CMD"

    echo "Finished run with scaling=${scaling}"
    echo "==============================="
    echo ""
done

echo "ALL COMPLETED..."