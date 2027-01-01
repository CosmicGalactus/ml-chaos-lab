CREATE SCHEMA external_v1;
CREATE TABLE external_v1.predictions (
    project text NOT NULL,
    environment text NOT NULL,
    event_id text NOT NULL,
    model_version text NOT NULL,
    occurred_at timestamptz NOT NULL,
    received_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    payload jsonb NOT NULL,
    PRIMARY KEY (project, environment, event_id)
);
CREATE INDEX predictions_window ON external_v1.predictions
    (project, environment, model_version, occurred_at);
CREATE TABLE external_v1.label_revisions (
    project text NOT NULL,
    environment text NOT NULL,
    event_id text NOT NULL,
    revision integer NOT NULL CHECK (revision > 0),
    observed_at timestamptz NOT NULL,
    received_at timestamptz NOT NULL DEFAULT statement_timestamp(),
    payload jsonb NOT NULL,
    PRIMARY KEY (project, environment, event_id, revision)
);
-- No foreign key to predictions. Labels may arrive first.
CREATE INDEX labels_window ON external_v1.label_revisions
    (project, environment, observed_at);
