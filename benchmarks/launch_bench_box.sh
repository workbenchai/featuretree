#!/bin/bash
# launch_bench_box.sh — stage the pinned code and launch the self-terminating campaign box.
# Run LOCALLY. Prereqs: aws sso login --profile workbench-aws; a clean committed tree.
#
#   benchmarks/launch_bench_box.sh            # stages HEAD and launches
#
# The box runs benchmarks/aws_bench_job.sh (benchE/B/F/A + F360 + MFInstSeg re-measure),
# uploads results to $BUCKET/campaign1/results/, and terminates itself (16 h failsafe).
set -euo pipefail

PROFILE=workbench-aws
REGION=us-east-1
BUCKET=s3://wb-featuretree-bench-839026370373
PREFIX="$BUCKET/campaign1"
TYPE=c7a.16xlarge
STAGES="${1:-}"                       # optional: stage list for this box, e.g. "benchF benchA"
NAME_TAG="ft-bench-$(echo "${STAGES:-campaign1}" | tr ' ' '+')"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

COMMIT=$(git -C "$REPO" rev-parse --short HEAD)
if [ -n "$(git -C "$REPO" status --porcelain -- '*.py')" ]; then
    echo "refusing: uncommitted .py changes — the campaign must run a pinned commit" >&2
    exit 1
fi

echo "== staging featuretree @ $COMMIT =="
git -C "$REPO" archive --format=tar.gz -o /tmp/featuretree.tar.gz HEAD
aws s3 cp /tmp/featuretree.tar.gz "$PREFIX/stage/" --profile $PROFILE --only-show-errors
echo "$COMMIT" | aws s3 cp - "$PREFIX/stage/COMMIT" --profile $PROFILE

AMI=$(aws ssm get-parameter --profile $PROFILE --region $REGION \
    --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)

cat > /tmp/userdata.sh <<EOF
#!/bin/bash
exec > /var/log/campaign-boot.log 2>&1
# NOT sudo -i with an inline multi-line block: the login shell re-evaluates it,
# collapsing newlines and stripping quotes -- the first campaign died at line 1
# ("export: 's3://...': not a valid identifier"). A real script file instead.
cat > /home/ec2-user/boot.sh <<BOOT
export RESULTS_S3="$PREFIX"
export STAGES="$STAGES"
aws s3 cp "$PREFIX/stage/featuretree.tar.gz" /tmp/
mkdir -p ~/ftboot && tar xzf /tmp/featuretree.tar.gz -C ~/ftboot
bash ~/ftboot/benchmarks/aws_bench_job.sh
BOOT
chown ec2-user:ec2-user /home/ec2-user/boot.sh
sudo -u ec2-user -H bash /home/ec2-user/boot.sh
EOF

echo "== launching $TYPE ($AMI) =="
aws ec2 run-instances --profile $PROFILE --region $REGION \
    --image-id "$AMI" --instance-type $TYPE \
    --iam-instance-profile Name=wb-ft-bench-profile \
    --instance-initiated-shutdown-behavior terminate \
    --block-device-mappings '[{"DeviceName":"/dev/xvda","Ebs":{"VolumeSize":200,"VolumeType":"gp3"}}]' \
    --user-data file:///tmp/userdata.sh \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME_TAG},{Key=commit,Value=$COMMIT}]" \
    --query 'Instances[0].InstanceId' --output text
echo "== launched; watch $PREFIX/results/ and job.log =="
