#!/usr/bin/env sh
# Execution on the QPU ('run'). The counts are saved after every chunk
# (config.chunk_size, 100 circuits by default on QMIO) in
# <circuits_path>/<name>/mu_<percent>/execution_checkpoint.json. If the job
# reaches the time limit, submit the same command again: it resumes from the
# last chunk saved, and percents already finished are not executed again.
# Usage, from CV_and_birb_benchmark:
#   sbatch qmio/submit_run.sh experiments_definition/<file>.yml
#SBATCH -p qpu
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -J pcrb_run

. qmio/modules.sh

python main.py run "$1"
