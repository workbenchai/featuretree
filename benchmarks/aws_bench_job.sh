#!/bin/bash
# aws_bench_job.sh — the on-box benchmark campaign. Runs as ec2-user via user-data wrapper.
# SELF-TERMINATING: a boot-time failsafe shutdown is armed before any work starts, and the
# instance launches with --instance-initiated-shutdown-behavior terminate.
#
# Campaign: CADBench STEP families (benchE, benchB, benchF, benchA; 3,000 parts each), the
# Fusion 360 Gallery test split (1,725 designs), and the MFInstSeg test split re-measurement
# (9,375 parts) under the fixed recogniser — all from ONE pinned code tarball, so every
# number comes from one build. Results land in $RESULTS_S3 as one tarball per family.
set -euo pipefail

RESULTS_S3="${RESULTS_S3:?set RESULTS_S3, e.g. s3://bucket/prefix}"
STAGE_S3="${STAGE_S3:-$RESULTS_S3/stage}"
WORKERS_REC="${WORKERS_REC:-48}"      # 56 OOM-killed benchE at part 2,910 on 128 GB
WORKERS_SCORE="${WORKERS_SCORE:-24}"

sudo shutdown -h +960                           # hard failsafe: box dies in 16 h no matter what
trap 'kill "${SYNC_PID:-0}" 2>/dev/null; aws s3 cp /tmp/job.log "$RESULTS_S3/job.log" || true; sudo shutdown -h now' EXIT
exec > >(tee /tmp/job.log) 2>&1

echo "== deps =="
sudo dnf install -y -q python3.11 python3.11-pip git unzip libglvnd-opengl mesa-libGL || true
# 64 GB swap: a burst of heavy parts must page, not summon the OOM killer
sudo fallocate -l 64G /swapfile && sudo chmod 600 /swapfile && \
    sudo mkswap /swapfile >/dev/null && sudo swapon /swapfile || echo "swap setup failed; continuing"
# partial-results sync: a crash costs at most five minutes of compute, never a stage
( while true; do
      for f in ~/runs/*/records.jsonl; do
          [ -f "$f" ] && aws s3 cp "$f" \
              "$RESULTS_S3/partial/$(basename "$(dirname "$f")")_records.jsonl" --quiet || true
      done
      sleep 300
  done ) & SYNC_PID=$!
python3.11 -m venv ~/ft-venv
~/ft-venv/bin/pip install -q build123d trimesh numpy scipy shapely scikit-image libigl \
    networkx rtree pyarrow pandas huggingface_hub
python3.11 -m venv ~/score-venv
~/score-venv/bin/pip install -q trimesh numpy scipy manifold3d open3d pymeshlab datasets \
    pyarrow pandas tabulate cadquery pebble tqdm torch --index-url https://pypi.org/simple

echo "== code =="   # featuretree tarball and CADBench repo are staged in S3 by the launcher
aws s3 cp "$RESULTS_S3/stage/featuretree.tar.gz" /tmp/ && mkdir -p ~/featuretree && \
    tar xzf /tmp/featuretree.tar.gz -C ~/featuretree
aws s3 cp "$RESULTS_S3/stage/cadbench_repo.tar.gz" /tmp/ && mkdir -p ~/cadbench && \
    tar xzf /tmp/cadbench_repo.tar.gz -C ~/cadbench

# STAGES: which parts of the campaign this box runs, so stages can fan out
# across parallel boxes. Default: the whole campaign in sequence.
STAGES="${STAGES:-benchE benchB benchF benchA f360 mfinstseg}"
has () { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac; }
echo "== stages: $STAGES =="

echo "== data =="
mkdir -p ~/data/cadbench ~/data/f360
if has benchE || has benchB || has benchF || has benchA || has benchEredo; then
~/ft-venv/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('DeCoDELab/CADBench', repo_type='dataset', local_dir='/home/ec2-user/data/cadbench',
                  allow_patterns=['data/bench1A-*', 'data/bench0-*', 'data/bench0F-*', 'data/bench1B-*'])
EOF
fi
if has f360; then
    # our own staged copy first (the public bucket failed silently once and the
    # crash ended the campaign); fall back to the public URL
    aws s3 cp "$STAGE_S3/f360_r101.zip" /tmp/r101.zip --quiet || \
    curl -sS -L -o /tmp/r101.zip \
      "https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/reconstruction/r1.0.1/r1.0.1.zip"
    unzip -q /tmp/r101.zip -d ~/data/f360 && rm /tmp/r101.zip
fi

resume_from_partial () {  # stage-name: seed records from the last box's sync, minus timeouts,
    local name="$1"       # so a relaunch re-runs only unfinished and timed-out parts
    mkdir -p ~/runs/"$name"
    if [ ! -s ~/runs/"$name"/records.jsonl ] && \
       aws s3 cp "$RESULTS_S3/partial/${name}_records.jsonl" /tmp/"$name"_prev.jsonl --quiet 2>/dev/null; then
        grep -v '"reason": "timeout after' /tmp/"$name"_prev.jsonl > ~/runs/"$name"/records.jsonl || true
        echo "== $name resumes over $(wc -l < ~/runs/"$name"/records.jsonl) kept records =="
    fi
}

recognize () {   # out-name, runner args...   never fatal: the runner is resumable, so a
    local name="$1"; shift                    # crash (OOM) gets ONE retry at half workers,
    echo "== recognize $name =="              # and a failed stage still uploads and moves on
    resume_from_partial "$name"
    ~/ft-venv/bin/python ~/featuretree/benchmarks/cadbench_run.py "$@" \
        --out ~/runs/"$name" --workers "$WORKERS_REC" --timeout 240 || {
        echo "== $name runner died; resuming once at $((WORKERS_REC / 2)) workers =="
        ~/ft-venv/bin/python ~/featuretree/benchmarks/cadbench_run.py "$@" \
            --out ~/runs/"$name" --workers "$((WORKERS_REC / 2))" --timeout 240 || \
            echo "== $name INCOMPLETE after retry; shipping what exists =="
    }
}

run_family () {  # name, shard-glob
    local name="$1"; shift
    recognize "$name" "$@"
    echo "== score $name =="
    timeout 7200 ~/score-venv/bin/python ~/featuretree/benchmarks/cadbench_score.py ~/runs/"$name" \
        --cadbench-repo ~/cadbench --out ~/runs/"$name"/metrics.json || true
    tar czf /tmp/"$name"_full.tar.gz -C ~/runs "$name" --exclude "$name/steps" --exclude "$name/gt" || true
    aws s3 cp /tmp/"$name"_full.tar.gz "$RESULTS_S3/results/" || true
    aws s3 cp ~/runs/"$name"/metrics.json "$RESULTS_S3/results/${name}_metrics.json" || true
}

if has benchE; then run_family benchE ~/data/cadbench/data/bench1A-*.parquet; fi
if has benchEredo; then   # legacy alias: plain benchE now resumes from the partial sync
    run_family benchE ~/data/cadbench/data/bench1A-*.parquet
fi
if has benchB; then run_family benchB ~/data/cadbench/data/bench0-*.parquet; fi
if has benchF; then run_family benchF ~/data/cadbench/data/bench0F-*.parquet; fi
if has benchA; then run_family benchA ~/data/cadbench/data/bench1B-*.parquet; fi

if has f360; then
echo "== F360 test split =="
~/ft-venv/bin/python - <<'EOF' || echo "== f360 split FAILED; skipping stage =="
import json
tt = json.load(open('/home/ec2-user/data/f360/r1.0.1/train_test.json'))
root = '/home/ec2-user/data/f360/r1.0.1/reconstruction'
open('/home/ec2-user/f360_steps.txt', 'w').write(
    '\n'.join(f'{root}/{i}.step' for i in tt['test']))
EOF
recognize f360 --steps-list ~/f360_steps.txt
tar czf /tmp/f360_full.tar.gz -C ~/runs f360 --exclude f360/steps --exclude f360/gt || true
aws s3 cp /tmp/f360_full.tar.gz "$RESULTS_S3/results/" || true
fi

if has mfinstseg; then
echo "== MFInstSeg re-measurement (9,375 parts, fixed recogniser) =="
aws s3 cp "$RESULTS_S3/stage/mfinstseg_steps.tgz" /tmp/ && mkdir -p ~/data/mfsteps && \
    tar xzf /tmp/mfinstseg_steps.tgz -C ~/data/mfsteps && rm /tmp/mfinstseg_steps.tgz
find ~/data/mfsteps -name "*.step" | sort > ~/mfinstseg_steps.txt
wc -l ~/mfinstseg_steps.txt
recognize mfinstseg --steps-list ~/mfinstseg_steps.txt
tar czf /tmp/mfinstseg_full.tar.gz -C ~/runs mfinstseg --exclude mfinstseg/steps \
    --exclude mfinstseg/gt --exclude mfinstseg/gen || true
aws s3 cp /tmp/mfinstseg_full.tar.gz "$RESULTS_S3/results/" || true
aws s3 cp ~/runs/mfinstseg/records.jsonl "$RESULTS_S3/results/mfinstseg_records.jsonl" || true
fi

echo "== campaign complete: $STAGES =="
