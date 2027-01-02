#!/bin/sh
# Executed once by the official PostgreSQL entrypoint in the dedicated demo cluster.
set -eu
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv password EXTERNAL_WRITER_PASSWORD
CREATE ROLE external_writer LOGIN PASSWORD :'password';
SQL
