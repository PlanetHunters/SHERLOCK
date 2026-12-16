#!/bin/bash
# Checks a published release the way a new user gets it: from PyPI, in a clean container, with only the system tools that the
# documentation lists. Run it after every release, before announcing it.
# Usage: tools/verify_release.sh VERSION [TIC_ID]   (needs Docker and internet; takes about 10 minutes)
set -e
VERSION="${1:?Usage: $0 VERSION [TIC_ID]}"
TARGET="${2:-305048087}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
cat > "${WORK}/check.sh" <<INNER
set -e
export DEBIAN_FRONTEND=noninteractive MPLBACKEND=Agg CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=3
apt-get update -qq && apt-get install -y -qq gcc gfortran poppler-utils > /dev/null
pip install -q -U pip
pip install --no-cache-dir -q sherlockpipe==${VERSION} 2>&1 | tail -3
python -c "import sherlockpipe; assert sherlockpipe.__version__ == '${VERSION}', sherlockpipe.__version__; print('installed', sherlockpipe.__version__)"
pdfinfo -v 2>&1 | head -1
for module in "" .update .fit .vet .stability .plan .emls .moriarty .ir; do
  python -W ignore -m "sherlockpipe\${module}" --help > /dev/null 2>&1 || { echo "python -m sherlockpipe\${module} --help fails"; exit 1; }
  echo "sherlockpipe\${module} --help ok"
done
python -m pip check || echo "pip check reported conflicts (above)"
mkdir /work && cd /work
printf "TARGETS:\n  'TIC ${TARGET}':\n    SECTORS: [2]\nEXPTIME: [120]\nPERIOD_MIN: 0.5\nPERIOD_MAX: 8\nMAX_RUNS: 1\nCPU_CORES: 2\nDETREND_CORES: 2\n" > p.yaml
python -m sherlockpipe --properties p.yaml --explore > explore.log 2>&1 || true
ls /work/TIC*/lc.csv > /dev/null 2>&1 || { echo "the explore run built no light curve:"; grep -E "Error|Traceback" -A3 explore.log | tail -15; exit 1; }
echo "explore ok: the light curve was built"
INNER
docker run --rm -v "${WORK}:/check" python:3.11-slim bash /check/check.sh
echo "release ${VERSION} verified"
