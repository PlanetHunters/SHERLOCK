FROM python:3.11.13

# The minimum SHERLOCK needs is gcc, gfortran and poppler-utils (pdfinfo and pdftoppm, required by the vetting report:
# do not remove it); the rest of the packages are extras kept for convenience. See docs/source/installation.rst.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y build-essential libssl-dev \
    libbz2-dev libssl-dev libreadline-dev \
    libffi-dev libsqlite3-dev tk-dev libpng-dev libfreetype6-dev \
    gfortran gcc locales python3-tk \
    poppler-utils \
    libhdf5-dev \
    nano
RUN sed -i '/en_US.UTF-8/s/^# //g' /etc/locale.gen && locale-gen
ENV LANG=en_US.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=en_US.UTF-8
RUN python3 --version
RUN python3 -m pip install pip -U
RUN python3 -m pip install setuptools -U
RUN python3 -m pip install extension-helpers -U
RUN python3 -m pip install wheel -U
RUN python3 -m pip install Cython
RUN python3 -m pip install numpy==2.1.1
# The image of a release carries exactly that release: python-publish.yml passes the tag as SHERLOCK_VERSION. The build runs seconds
# after the upload to PyPI and the index of pip can lag behind it, so it retries, and it fails (it never installs the previous
# version without saying so) if the installed version is not the asked one. Without SHERLOCK_VERSION (docker build -t sherlock .)
# it installs the latest.
ARG SHERLOCK_VERSION=
ARG SHERLOCK_INSTALL_ATTEMPTS=20
RUN if [ -z "${SHERLOCK_VERSION}" ]; then python3 -m pip install --no-cache-dir sherlockpipe; else \
      installed=no; \
      for attempt in $(seq 1 ${SHERLOCK_INSTALL_ATTEMPTS}); do \
        if python3 -m pip install --no-cache-dir "sherlockpipe==${SHERLOCK_VERSION}"; then installed=yes; break; fi; \
        echo "sherlockpipe ${SHERLOCK_VERSION} is not on the index yet (attempt ${attempt}), retrying in 30 s"; sleep 30; \
      done; \
      [ "${installed}" = yes ] && python3 -c "import importlib.metadata as m, sys; sys.exit(0 if m.version('sherlockpipe') == '${SHERLOCK_VERSION}' else 1)"; \
    fi
CMD ["/bin/bash"]
