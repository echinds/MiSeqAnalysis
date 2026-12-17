#!/bin/zsh

LABELS=("t0" "t24_M9c" "t24_M9cFY")
GROUPS=("meDCA" "bmDCA_edDCA_eaDCA_R1" "bmDCA_edDCA_eaDCA_R2")

FLASH_PATH="/Users/emily/FLASH-1.2.11/flash"
DATA_LOC="./raw_reads"

for ((j=1; j<=${#GROUPS[@]}; j+=1));
    for ((i=1; i<=${#LABELS[@]}; i+=1));
    do
            DATA_PATH="${DATA_LOC}/${GROUPS[$j]}_${LABELS[$i]}"
            ${FLASH_PATH} "${DATA_PATH}_R1.fastq.gz" "${DATA_PATH}_R2.fastq.gz" -o "${GROUPS[$j]}_${LABELS[$i]}" -d ./merged_reads -t 8 -M 250
    done
done