source "$(dirname "$0")/env.sh"
exec 9>"$FULL187/batch.lock"
flock -n 9
set +e
python -um palm_six.run >"$FULL187/logs/batch.log" 2>&1
code=$?
echo "$code" >"$FULL187/logs/batch.exit"
exit "$code"
