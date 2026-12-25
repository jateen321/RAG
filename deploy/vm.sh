#!/usr/bin/env bash
# Run a command on the server without a .pem file: deploy/vm.sh 'docker ps'
# Input is passed through, so files can be piped in. AWS accepts the throwaway
# key made here for 60 seconds, using your `aws login`.
set -euo pipefail

readonly NAME="${VM_NAME:-Gyaan_Sarthi}"
AWS=(aws --profile "${AWS_PROFILE:-default}" --region "${AWS_REGION:-ap-south-1}" --output text)
fail() { echo "FAILED: $*" >&2; exit 1; }

read -r id ip < <("${AWS[@]}" ec2 describe-instances \
  --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=running" \
  --query 'Reservations[0].Instances[0].[InstanceId,PublicIpAddress]' < /dev/null) \
  || fail "could not ask AWS for the server. Try: aws login"
[[ "$id" == i-* ]] || fail "no running server is named $NAME."

dir="$(mktemp -d)"
trap 'rm -rf "$dir"' EXIT
ssh-keygen -q -t ed25519 -N '' -C throwaway -f "$dir/key"
"${AWS[@]}" ec2-instance-connect send-ssh-public-key --instance-id "$id" \
  --instance-os-user ec2-user --ssh-public-key "file://$dir/key.pub" < /dev/null > /dev/null \
  || fail "AWS did not accept the temporary key."

# The public IP changes after a stop, but the server's identity key does not, so
# it is saved in known_hosts under a fixed name instead of the address.
ssh -i "$dir/key" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 \
  -o ServerAliveInterval=10 -o HostKeyAlias="$NAME" ${VM_SSH_OPTIONS:-} "ec2-user@$ip" "$@"
