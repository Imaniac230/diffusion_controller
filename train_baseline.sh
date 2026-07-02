#!/bin/bash

if [ $# -ne 3 ]; then
  echo "1. Algorithm? [ddiffpg, dipo, sac, td3, diffq, consistac] 2. Observation history? [true, false] 3. Goal direction? [true, false]"
  exit 1
fi

path=outputs/ais
algo="$1"
hist="$2"
hist=$(echo "$hist" | tr '[:upper:]' '[:lower:]')
while [[ $hist != "true" ]] && [[ $hist != "false" ]]; do
    read -rp "Observation history? [true, false] " hist
    hist=$(echo "$hist" | tr '[:upper:]' '[:lower:]')
done
goalDirection="$3"
goalDirection=$(echo "$goalDirection" | tr '[:upper:]' '[:lower:]')
while [[ $goalDirection != "true" ]] && [[ $goalDirection != "false" ]]; do
    read -rp "Goal direction? [true, false] " goalDirection
    goalDirection=$(echo "$goalDirection" | tr '[:upper:]' '[:lower:]')
done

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
  if [[ $hist == "true" ]]; then
    iterPath=hist_"$iterPath"
  fi

  ret=1
  while [ $ret -ne 0 ]; do
    python scripts/train.py hydra.run.dir="$path"/"$algo"/"$iterPath"/ algo="$algo"_algo env.use_goal_direction_in_observation="$goalDirection" use_obs_history="$hist" seed=${seeds[iter-1]} algo.update_times=16
    ret=$?
    if [ $ret -ne 0 ]; then
      echo "Failed to run iter $iter (exit code: $ret) ! Retrying in 3 seconds ..."
      sleep 3
    fi
  done
done
