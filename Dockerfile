# FleetWatch exporter image.
# Minimal: install the package, expose the Prometheus /metrics port, and run the
# simulator-backed exporter so the container is useful out of the box.
FROM python:3.11-slim

WORKDIR /app

# Install deps first for better layer caching.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

EXPOSE 9477

# Override the CMD to change fault injection, node count, etc. e.g.:
#   docker run -p 9477:9477 fleetwatch serve --inject straggler --nodes 16
ENTRYPOINT ["fleetwatch"]
CMD ["serve", "--inject", "ecc", "--port", "9477"]
