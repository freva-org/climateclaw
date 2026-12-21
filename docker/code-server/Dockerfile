ARG VERSION=latest
FROM ghcr.io/freva-org/climateclaw-base:${VERSION}

RUN dnf install -y gcc gcc-c++ make python3-devel \
    && dnf clean all

COPY docker/code-server/pyproject.toml /app/pyproject.toml

# Export requirements from pyproject.toml into a file
RUN conda run -n env uv export --format requirements-txt --no-hashes -o /tmp/requirements.txt
# Install exactly those requirements into the env's interpreter
RUN conda run -n env uv pip install --no-cache-dir --system \
    --python "/opt/conda/envs/env/bin/python" \
    -r /tmp/requirements.txt

# Install Python deps via uv (this replaces `pip install ...`)
RUN conda run -n env uv pip install \
    freva-client numpy matplotlib pandas xarray scipy netcdf4 cartopy contourpy \
    geopy aiohttp requests scikit-learn geopandas healpy easygems astropy \
    imageio pypdf fpdf2 openpyxl s3fs

# xesmf needs the compiled ESMF library and its esmpy bindings, which are only
# packaged on conda-forge; installing xesmf with pip gets only the Python wrapper.
RUN conda install -n env -y -c conda-forge xesmf \
    && conda clean -afy
# esmpy locates ESMF through ESMFMKFILE, which conda only sets when the env is
# activated; the server starts Python without activating it.
ENV ESMFMKFILE=/opt/conda/envs/env/lib/esmf.mk

EXPOSE ${CLIMATECLAW_MCP_PORT:-8051}

COPY src /app/src
RUN mkdir -p /app/cache

# Launch CI server
CMD uvicorn climateclaw.tools.code.server:app \
    --host ${CLIMATECLAW_MCP_HOST:-0.0.0.0} \
    --port ${CLIMATECLAW_MCP_PORT:-8051} \
    --proxy-headers
