source "$(dirname "$0")/env.sh"
exec python -um palm_six.viewer >> "$FULL187/logs/view.log" 2>&1
