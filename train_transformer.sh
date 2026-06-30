#!/bin/bash

if [ $# -ne 3 ]; then
  echo "1. Algorithm? [dtdiffpg, tdipo] 2. AdaLN? [true, false] 3. Goal direction? [true, false]"
  exit 1
fi

path=outputs/ais
algo="$1"
adaln="$2"
adaln=$(echo "$adaln" | tr '[:upper:]' '[:lower:]')
while [[ $adaln != "true" ]] && [[ $adaln != "false" ]]; do
    read -rp "AdaLN? [true, false] " adaln
    adaln=$(echo "$adaln" | tr '[:upper:]' '[:lower:]')
done
goalDirection="$3"
goalDirection=$(echo "$goalDirection" | tr '[:upper:]' '[:lower:]')
while [[ $goalDirection != "true" ]] && [[ $goalDirection != "false" ]]; do
    read -rp "Goal direction? [true, false] " goalDirection
    goalDirection=$(echo "$goalDirection" | tr '[:upper:]' '[:lower:]')
done

gptInit="true"
if [[ $adaln == "true" ]]; then
  gptInit="false"
fi

seeds=(42 1337 25519 50000 60000 448 1743 25925 70000 80000 100000 110000 90000)
iters=(1 2 3 4 5)

continue="f"; echo "Will train using seeds:"
for s in "${iters[@]}"; do echo "$s: ${seeds[s-1]}"; done
while [[ $continue != "n" ]] && [[ $continue != "y" ]]; do
    read -rp "Continue? (y/n) " continue
done
if [[ $continue == "n" ]]; then exit 0; fi

export DEBUG=0

for iter in "${iters[@]}"; do
  iterPath="$iter"
  if [[ $goalDirection == "true" ]]; then
    iterPath=goaldir_"$iterPath"
  else
    iterPath=goal_"$iterPath"
  fi
  if [[ $adaln == "true" ]]; then
    iterPath=adaln_"$iterPath"
  else
    iterPath=xattn_"$iterPath"
  fi

  ret=1
  while [ $ret -ne 0 ]; do
    python scripts/train.py hydra.run.dir="$path"/"$algo"/"$iterPath"/ algo="$algo"_algo env.use_goal_direction_in_observation="$goalDirection" algo.adaptive_layer_norm="$adaln" algo.gpt_encoder.use_gpt_init="$gptInit" algo.gpt_decoder.use_gpt_init="$gptInit" seed=${seeds[iter-1]}
    ret=$?
    if [ $ret -ne 0 ]; then
      echo "Failed to run iter $iter (exit code: $ret) ! Retrying in 3 seconds ..."
      sleep 3
    fi
  done
done
