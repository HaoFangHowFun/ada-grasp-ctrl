set -e
SIX=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$SIX/../ada-grasp-production/output/a1_weld200_20261228_2155/env.sh"
export SIX WELD_BASE=$FULL187 FULL187=$SIX/output/six_01 PYTHONPATH=$SIX/src:$SIX/script MPLCONFIGDIR=$SIX/output/six_01/mpl
cd "$SIX"
