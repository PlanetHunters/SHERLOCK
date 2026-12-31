#!/bin/bash
# Checks the Docker image of a release, which python-publish.yml builds and pushes to Docker Hub right after the upload to PyPI
# (sherlockpipe/sherlockpipe:VERSION and :latest). It is part of the release: run it after tools/verify_release.sh, before announcing.
# It pulls the image as a user does and checks that it holds exactly VERSION, that the dependencies it brings are the ones that
# setup.py pins, that Poppler is there and that the commands answer. `latest` must be the same image as VERSION when VERSION is
# the newest release (pass --not-latest to skip that check for an older version).
# Usage: tools/verify_image.sh VERSION [--not-latest]   (needs Docker and internet)
set -e
VERSION="${1:?Usage: $0 VERSION [--not-latest]}"
IMAGE="sherlockpipe/sherlockpipe"
docker pull -q "${IMAGE}:${VERSION}" > /dev/null
docker run --rm "${IMAGE}:${VERSION}" bash -c '
set -e
python3 - <<PY
import importlib.metadata as m, sys
version = "'"${VERSION}"'"
installed = m.version("sherlockpipe")
assert installed == version, f"the image holds sherlockpipe {installed}, not {version}"
print("sherlockpipe", installed)
pinned = {}
for requirement in m.requires("sherlockpipe") or []:
    name, _, rest = requirement.partition("==")
    if rest and name.strip().lower() in ("dearwatson", "alexfitter", "lcbuilder", "exoml", "transitleastsquares", "tkmatrix"):
        pinned[name.strip()] = rest.split(";")[0].strip().strip("\"\x27")
for name, wanted in sorted(pinned.items()):
    found = m.version(name)
    assert found == wanted, f"{name}: the image holds {found}, setup.py pins {wanted}"
    print(f"{name} {found}")
PY
pdfinfo -v 2>&1 | head -1
for module in "" .update .fit .vet .stability .plan .emls .moriarty .ir; do
  python3 -W ignore -m "sherlockpipe${module}" --help > /dev/null 2>&1 || { echo "python -m sherlockpipe${module} --help failed"; exit 1; }
done
echo "the 9 commands answer --help"
python3 -m pip check
'
if [ "${2:-}" != "--not-latest" ]; then
  version_id="$(docker image inspect "${IMAGE}:${VERSION}" --format '{{.Id}}')"
  docker pull -q "${IMAGE}:latest" > /dev/null
  latest_id="$(docker image inspect "${IMAGE}:latest" --format '{{.Id}}')"
  [ "${version_id}" = "${latest_id}" ] || { echo "latest is not the image of ${VERSION} (${latest_id:0:19} against ${version_id:0:19})"; exit 1; }
  echo "latest is the image of ${VERSION}"
fi
echo "image ${VERSION} verified"
